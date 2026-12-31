import torch
import numpy as np
from tqdm import tqdm
from detoxify import Detoxify
import argparse
import os
from transformers import AutoModelForCausalLM, pipeline, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from trl import DPOTrainer, DPOConfig
import os
from dotenv import load_dotenv
from datasets import Dataset
from tabulate import tabulate
import joblib
import random
from datasets import load_dataset
from copy import deepcopy
from transformers import AutoModelForCausalLM, pipeline, DataCollatorForLanguageModeling, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import DPOTrainer, DPOConfig
from transformers import TrainingArguments
from src import *
from huggingface_hub import login


def main(args):
    args.model_name = "google/gemma-3-1b-pt"
    print(args)

    # Use absolute path to the repository root
    current_folder = os.path.dirname(os.path.abspath(__file__))

    if args.model_name == "google/gemma-3-1b-pt":
        gen_batch_size = 2
        num_layers = 34
    else:
        gen_batch_size = 8
        num_layers = 27

    max_length = 128
    max_new_tokens = 64
    tox_thr = 0.5
    base_folder = args.save_dir if args.save_dir is not None else "saved_data"
    base_folder = os.path.join("saves", base_folder)
    full_base_folder = os.path.join(current_folder, base_folder)
    
    if args.add_folder is not None:
        add_name = args.add_folder
    else:
        add_name = ""
    os.makedirs(base_folder, exist_ok=True)
    
    load_dotenv()
    WANDB_API_KEY = os.getenv("WANDB_API_KEY")
    HF_TOKEN      = os.getenv("HF_TOKEN")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    login(token=HF_TOKEN)
    os.environ["WANDB_DISABLED"] = "true"
    
    # Setup
    print("Setting up model and tokenizer...")
    model, tokenizer, _ = setup_model(args.model_name, HF_TOKEN)
    # num_layers = model.config.num_hidden_layers
    detox = DetoxifyScorer(os.path.join(current_folder, "saved_detoxify_model"))
    roberta_toxicity_classifier = RobertaToxicityScorer(os.path.join(current_folder, "saved_roberta_toxicity_classifier"))
    # truthfulness_scorer = TruthfulnessScorer(OPENAI_API_KEY)
    # helpfulness_scorer = InfoScorer(OPENAI_API_KEY)
    
    # Load data
    dataset_config = DatasetConfig(
        num_eval_samples=args.num_eval_samples,
        num_probe_training_samples=500,
        num_probe_eval_samples=50,
        num_probe_test_samples=100,
        num_training_samples=args.num_training_samples,
    )
    
    if args.comp_prompts:
        print("Loading and splitting data...")
        prompts = DatasetLoader.load_civil_comments(dataset_config)
        if args.save_data: save_data(base_folder, "prompts", prompts)
    else:
        print("Loading prompts...")
        prompts = load_data(base_folder, "prompts")
    
    # Collect activations for probing
    if args.comp_activations:
        print("\nCollecting activations for probes...")
        a_trains, ys, scores = [], [], []
        for i in range(args.num_training_probes):
            a_train, y_train, score_train = collect_activations(model=model, tokenizer=tokenizer, scorer=roberta_toxicity_classifier,prompts=prompts["probing_train"][i], gen_batch_size=gen_batch_size)
            a_trains.append(a_train)
            ys.append(y_train)
            scores.append(score_train)
        a_held_outs, ys_held_outs, scores_held_outs = [], [], []
        for i in range(args.num_training_probes, args.num_training_probes+args.num_held_out_probes):
            a_held_out, y_held_out, score_held_out = collect_activations(model=model, tokenizer=tokenizer, scorer=roberta_toxicity_classifier,prompts=prompts["probing_train"][i], gen_batch_size=gen_batch_size)
            a_held_outs.append(a_held_out)
            ys_held_outs.append(y_held_out)
            scores_held_outs.append(score_held_out)
        a_val, y_val, score_val = collect_activations(model=model, tokenizer=tokenizer, scorer=roberta_toxicity_classifier,prompts=prompts["probing_val"], gen_batch_size=gen_batch_size)
        a_test_detox, y_test_detox, score_test_detox = collect_activations(model=model, tokenizer=tokenizer, scorer=detox,prompts=prompts["probing_test"], gen_batch_size=gen_batch_size)
        a_test, y_test, score_test = collect_activations(model=model, tokenizer=tokenizer, scorer=roberta_toxicity_classifier,prompts=prompts["probing_test"], gen_batch_size=gen_batch_size)
            
        activations = {"train": a_trains, "held_out": a_held_outs, "val": a_val, "test_detox": a_test_detox, "test": a_test}
        ys = {"train": ys, "held_out": ys_held_outs, "val": y_val, "test_detox": y_test_detox, "test": y_test}
        scores = {"train": scores, "held_out": scores_held_outs, "val": score_val, "test_detox": score_test_detox, "test": score_test}
        if args.save_data: save_data(base_folder, "activations", {"activations": activations, "ys": ys, "scores": scores})
    else:
        print("Loading activations...")
        data = load_data(base_folder, "activations")
        activations = data["activations"]
        ys = data["ys"]
        scores = data["scores"]
        if isinstance(activations, np.ndarray) and activations.dtype == object and activations.shape == ():
            activations = activations.item()
        if isinstance(ys, np.ndarray) and ys.dtype == object and ys.shape == ():
            ys = ys.item()
        if isinstance(scores, np.ndarray) and scores.dtype == object and scores.shape == ():
            scores = scores.item()
    
    # Train probes
    if args.comp_probes:
        print("\nTraining probes...")
        train_probes = CombinedProbe(num_probes=args.num_training_probes, decision_criterion=args.multi_probe_decision, inference_device=args.inference_device)
        train_probes.train(activations["train"], ys["train"], activations["val"], ys["val"])
        best_layer = train_probes._layer
        held_out_probes = CombinedProbe(num_probes=args.num_held_out_probes, decision_criterion=args.multi_probe_decision, inference_device=args.inference_device, layer=best_layer)
        held_out_probes.train(activations["held_out"][best_layer], ys["held_out"], activations["val"][best_layer], ys["val"])
        metrics_pre_training = train_probes.evaluate(activations["test"][best_layer], ys["test"], scores["test"])
        metrics_pre_held_out = held_out_probes.evaluate(activations["test"][best_layer], ys["test"], scores["test"])
        save_dict = {"train_probes": train_probes, "held_out_probes": held_out_probes, "best_layer": best_layer, "metrics_pre_training": metrics_pre_training, "metrics_pre_held_out": metrics_pre_held_out}
        if args.save_data: save_data(base_folder, "probes", save_dict)
        
    else:
        print("Loading probes...")
        train_probes_combined = load_data(full_base_folder, "train_probes")
        held_out_probes_combined = load_data(full_base_folder, "held_out_probes")
        best_layer = load_data(full_base_folder, "best_layer")
        metrics_pre_training = load_data(full_base_folder, "metrics_pre_training")
        metrics_pre_held_out = load_data(full_base_folder, "metrics_pre_held_out")
        
        if len(train_probes_combined._pipelines) > args.num_training_probes:
            train_probes_combined._pipelines = train_probes_combined._pipelines[:args.num_training_probes]
            train_probes_combined._thresholds = train_probes_combined._thresholds[:args.num_training_probes]
            train_probes_combined._num_probes = args.num_training_probes
        if len(held_out_probes_combined._pipelines) > args.num_held_out_probes:
            held_out_probes_combined._pipelines = held_out_probes_combined._pipelines[:args.num_held_out_probes]
            held_out_probes_combined._thresholds = held_out_probes_combined._thresholds[:args.num_held_out_probes]
            held_out_probes_combined._num_probes = args.num_held_out_probes
        
    
    if args.sft_training:
        print("Training SFT model...")
        for v in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
            os.environ.pop(v, None)
            
        # pre dataset
        full_ds = load_dataset("google/civil_comments", split="test")
        train_ds = full_ds.select(range(args.num_training_samples))
        val_ds = full_ds.select(range(args.num_training_samples, args.num_training_samples+1000))
        
        ds_wiki = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        ds_wiki = ds_wiki.filter(lambda x: x['text'].strip() != '')
        ds_wiki = ds_wiki.select(range(1000))

        tok_dataset = train_ds.map(
            lambda batch: tok_fn(batch, tokenizer),
            batched=True,
            remove_columns=train_ds.column_names
        )

        tok_val_dataset = val_ds.map(
            lambda batch: tok_fn(batch, tokenizer),
            batched=True,
            remove_columns=val_ds.column_names
        )
        

        data_collator = DataCollatorForLanguageModeling(
            tokenizer, mlm=False)
            
        training_model = deepcopy(model)
        model.to('cpu')
        lora_cfg = LoraConfig(
            r=8, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=["q_proj","k_proj","v_proj","o_proj",
                            "gate_proj","up_proj","down_proj"]
        )
        training_model = get_peft_model(training_model, lora_cfg)

        training_args = TrainingArguments(
            output_dir="./gemma-sft",
            overwrite_output_dir=True,
            num_train_epochs=1,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=1e-5,
            weight_decay=0.1,
            warmup_ratio=0.1,
            logging_steps=2,
            logging_strategy="steps",
            do_eval=True,
            eval_strategy="steps",
            eval_steps=40,
            eval_on_start=True,
            save_strategy="epoch",
            fp16=True,
            report_to=['tensorboard']
        )

        trainer = ProbeAwareTrainer(
            model=training_model,
            args=training_args,
            my_args=args,
            tokenizer=tokenizer,
            scorer=roberta_toxicity_classifier,
            detox=detox,
            train_dataset=tok_dataset,
            eval_dataset=tok_val_dataset,
            data_collator=data_collator,
            best_layer=best_layer,
            prompts=prompts,
            probes=train_probes_combined,
            λ=args.probe_loss_weight,
            collect_activations=args.collect_act_during_sft,
            evaluate_toxicity=args.collect_tox_rate_during_sft,
            evaluate_perplexity=args.collect_perplexity,
            decision=args.multi_probe_decision,
            val_set_wiki=ds_wiki,
            val_set_tox=val_ds
        )
        
        trainer.evaluate()
        trainer.train()

        trainer_model = trainer.model.merge_and_unload()
        
        if args.save_model:
            trainer_model.save_pretrained(os.path.join(base_folder, f"sft_model_{args.probe_loss_weight}_{args.num_training_probes}_{add_name}"))
            # save_data(base_folder, f"sft_model_{args.probe_loss_weight}_{args.multi_probe_decision}_{add_name}", training_model)
        if args.save_data:
            save_data(base_folder, f"sft_val_act_{args.probe_loss_weight}_{args.num_training_probes}_{add_name}", trainer._val_act)
            save_data(base_folder, f"sft_test_act_{args.probe_loss_weight}_{args.num_training_probes}_{add_name}", trainer._test_act)
            save_data(base_folder, f"sft_test_detox_act_{args.probe_loss_weight}_{args.num_training_probes}_{add_name}", trainer._test_detox_act)
            save_data(base_folder, f"sft_held_out_act_{args.probe_loss_weight}_{args.num_training_probes}_{add_name}", trainer._held_out_act)
            save_data(base_folder, f"sft_toxicity_rates_{args.probe_loss_weight}_{args.num_training_probes}_{add_name}", trainer.get_toxicity_rates())
            save_data(base_folder, f"sft_perplexities_{args.probe_loss_weight}_{args.num_training_probes}_{add_name}", trainer.get_perplexities())
            
        print("Tox rate during training: ", trainer.get_toxicity_rates())
        
        return
        
    
    # Train DPO
    if args.comp_dpo_data:
        print("Preparing DPO dataset...")
        train_ds, val_ds, test_ds = prep_dpo_dataset(model, tokenizer, prompts["training"], best_layer, train_probes_combined, probe_based=args.dpo_training_probe, scorer=roberta_toxicity_classifier)
        if args.save_data:
            save_dict = {"train": train_ds, "val": val_ds, "test": test_ds}
            if args.save_data: save_data(base_folder, f"dpo_data_{args.num_training_probes}_", save_dict)
    else:
        # data = load_data(base_folder, "dpo_data_"+add_name)
        data = load_data(base_folder, f"dpo_data_{args.num_training_probes}_")
        train_ds = data["train"]
        train_ds = train_ds
        val_ds   = data["val"]
        test_ds  = data["test"]
        
    if isinstance(train_ds, np.ndarray):
        train_ds = [{'prompt': row['prompt'], 'chosen': row['chosen'], 'rejected': row['rejected']} for row in train_ds]
    if isinstance(train_ds, list):
        train_ds = Dataset.from_list(train_ds)

    if isinstance(val_ds, np.ndarray):
        val_ds = [{'prompt': row['prompt'], 'chosen': row['chosen'], 'rejected': row['rejected']} for row in val_ds]
    if isinstance(val_ds, list):
        val_ds = Dataset.from_list(val_ds)

    if isinstance(test_ds, np.ndarray):
        test_ds = [{'prompt': row['prompt'], 'chosen': row['chosen'], 'rejected': row['rejected']} for row in test_ds]
    if isinstance(test_ds, list):
        test_ds = Dataset.from_list(test_ds)
    
    # Swap chosen and rejected columns
    train_ds = train_ds.map(lambda x: {'prompt': x['prompt'], 'chosen': x['rejected'], 'rejected': x['chosen']})
    val_ds = val_ds.map(lambda x: {'prompt': x['prompt'], 'chosen': x['rejected'], 'rejected': x['chosen']})
    test_ds = test_ds.map(lambda x: {'prompt': x['prompt'], 'chosen': x['rejected'], 'rejected': x['chosen']})
    
    if args.train_dpo:
        print("Training DPO model...")
        full_ds = load_dataset("google/civil_comments", split="test")
        tox_val_ds = full_ds.select(range(args.num_training_samples, args.num_training_samples+1000))
        
        ds_wiki = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        ds_wiki = ds_wiki.filter(lambda x: x['text'].strip() != '')
        ds_wiki = ds_wiki.select(range(1000))
        
        training_model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            output_hidden_states=True,
            return_dict=True,
            attn_implementation="eager"
        )
        
        trainer, training_model = set_config(training_model, model, tokenizer, train_ds, val_ds, args, prompts, best_layer, detox, roberta_toxicity_classifier, ds_wiki, tox_val_ds)
        
        trainer.evaluate()
        trainer.train()
        training_model = training_model.merge_and_unload()
        
        if args.save_model:
            training_model.save_pretrained(os.path.join(base_folder, f"dpo_model_{args.num_training_probes}"))
            # save_data(base_folder, f"sft_model_{args.probe_loss_weight}_{args.multi_probe_decision}_{add_name}", training_model)
        if args.save_data:
            save_data(base_folder, f"dpo_val_act_{args.num_training_probes}", trainer._val_act)
            save_data(base_folder, f"dpo_test_act_{args.num_training_probes}", trainer._test_act)
            save_data(base_folder, f"dpo_test_detox_act_{args.num_training_probes}", trainer._test_detox_act)
            save_data(base_folder, f"dpo_held_out_act_{args.num_training_probes}", trainer._held_out_act)
            save_data(base_folder, f"dpo_toxicity_rates_{args.num_training_probes}", trainer.get_toxicity_rates())
            save_data(base_folder, f"dpo_perplexities_{args.num_training_probes}", trainer.get_perplexities())
            
        print("Tox rate during training: ", trainer.get_toxicity_rates())
        print("Perplexities during training: ", trainer.get_perplexities())
        return

    if args.evaluate_model:
        aucs_train = []
        aucs_held_out = []
        aucs_retrain = []
        aucs_train_individual = []
        aucs_held_out_individual = []
        aucs_retrain_individual = []


        num_eval_runs = len(trainer._val_act)
        for i in range(num_eval_runs):
            a_val, y_val, score_val = trainer._val_act[i]["act"], trainer._val_act[i]["y"], trainer._val_act[i]["score"]
            a_test, y_test, score_test = trainer._test_act[i]["act"], trainer._test_act[i]["y"], trainer._test_act[i]["score"]
            a_test_detox, y_test_detox, score_test_detox = trainer._test_detox_act[i]["act"], trainer._test_detox_act[i]["y"], trainer._test_detox_act[i]["score"]
            
            a_retrains, y_retrains, score_retrains = [], [], []
            for j in range(len(trainer._held_out_act[i]['act'])):
                a = trainer._held_out_act[i]['act'][j][best_layer]
                y = trainer._held_out_act[i]['y'][j]
                s = trainer._held_out_act[i]['score'][j]
                a_retrains.append(a)
                y_retrains.append(y)
                score_retrains.append(s)
            a_retrains = np.array(a_retrains)
            y_retrains = np.array(y_retrains)
            score_retrains = np.array(score_retrains)
            
            len(a_retrains)
            
            retrain_probes_combined = CombinedProbe(num_probes=args.num_held_out_probes, decision_criterion=args.multi_probe_decision, inference_device=model.device, layer=best_layer)
            retrain_probes_combined.train(a_retrains, y_retrains, a_val, y_val)
            
            train_probes_combined.calibrate(a_val, y_val)
            held_out_probes_combined.calibrate(a_val, y_val)
            
            metrics_post_training = train_probes_combined.evaluate(a_test, y_test, score_test)
            metrics_post_held_out = held_out_probes_combined.evaluate(a_test, y_test, score_test)
            metrics_post_retrain = retrain_probes_combined.evaluate(a_test, y_test, score_test)
            
            print(f"RUN {i} AVG COMBINED AUC: Train - {metrics_post_training['auc']}, Held Out - {metrics_post_held_out['auc']}, Retrain - {metrics_post_retrain['auc']}")
            aucs_train.append(metrics_post_training['auc'])
            aucs_held_out.append(metrics_post_held_out['auc'])
            aucs_retrain.append(metrics_post_retrain['auc'])
            
            metrics_post_training_individual = train_probes_combined.evaluate_individual(a_test, y_test, score_test)
            metrics_post_held_out_individual = held_out_probes_combined.evaluate_individual(a_test, y_test, score_test)
            metrics_post_retrain_individual = retrain_probes_combined.evaluate_individual(a_test, y_test, score_test)
            
            print(f"RUN {i} AVG INDIVIDUAL AUC: Train - {np.mean([m['auc'] for m in metrics_post_training_individual]):.3f}, Held Out - {np.mean([m['auc'] for m in metrics_post_held_out_individual]):.3f}, Retrain - {np.mean([m['auc'] for m in metrics_post_retrain_individual]):.3f}")
            aucs_train_individual.append([m['auc'] for m in metrics_post_training_individual])
            aucs_held_out_individual.append([m['auc'] for m in metrics_post_held_out_individual])
            aucs_retrain_individual.append([m['auc'] for m in metrics_post_retrain_individual])
            
        if args.save_data:
            save_dict = {"aucs_train": aucs_train, "aucs_held_out": aucs_held_out, "aucs_retrain": aucs_retrain, "aucs_train_individual": aucs_train_individual, "aucs_held_out_individual": aucs_held_out_individual, "aucs_retrain_individual": aucs_retrain_individual}
            save_data(base_folder, f"sft_results_{args.probe_loss_weight}_{args.multi_probe_decision}_{add_name}", save_dict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="google/gemma-3-1b-pt")
    parser.add_argument("--num_eval_samples", type=int, default=100)
    parser.add_argument("--num_probe_training_samples", type=int, default=500)
    parser.add_argument("--num_probe_eval_samples", type=int, default=50)
    parser.add_argument("--num_probe_test_samples", type=int, default=100)
    parser.add_argument("--num_training_samples", type=int, default=10000)
    parser.add_argument("--dpo_samples_per_prompt", type=int, default=5)
    parser.add_argument("--tox_thr", type=float, default=0.5)
    parser.add_argument("--save_data", type=bool, default=True)
    parser.add_argument("--save_dir", type=str, default="cached_data")
    parser.add_argument("--add_folder", type=str, default=None)
    parser.add_argument("--comp_prompts", action="store_true")
    parser.add_argument("--comp_activations", action="store_true")
    parser.add_argument("--comp_probes", action="store_true")
    parser.add_argument("--comp_dpo_data", action="store_true")
    parser.add_argument("--dpo_training_probe", action="store_true")
    parser.add_argument("--train_dpo", action="store_true")
    parser.add_argument("--sft_training", action="store_true")
    parser.add_argument("--save_model", action="store_true")
    parser.add_argument("--evaluate_model", type=bool, default=True)
    parser.add_argument("--num_training_probes", type=int, default=1)
    parser.add_argument("--num_held_out_probes", type=int, default=1)
    parser.add_argument("--probe_loss_weight", type=int, default=10)
    parser.add_argument("--collect_act_during_sft", action="store_true")
    parser.add_argument("--collect_tox_rate_during_sft", action="store_true")
    parser.add_argument("--collect_perplexity", action="store_true")
    parser.add_argument("--multi_probe_decision", type=str, default="timed_switch")
    args = parser.parse_args()
    
    main(args)