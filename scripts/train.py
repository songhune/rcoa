#!/usr/bin/env python3
"""
Training Script for R-CoA v3: Staged Training Pipeline

Stage 1: Anchor Head Pre-training (2-3 epochs)
    - InfoNCE loss only
    - Cross-lingual alignment
    - Freeze KG head

Stage 2: KG Head Training (2-3 epochs)
    - TransE loss
    - Load pre-trained anchor head (freeze)
    - Train KG head only

Stage 3: Joint Fine-tuning (1-2 epochs)
    - Both losses with small learning rate
    - Fine-tune both heads together
    - Optional: Add forgetting regularization
"""

import os
import sys
import json
import yaml
import argparse
import torch
import torch.nn.functional as F
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from rcoa.models.rcoa_v3 import (
    create_rcoa_v3_model,
    infonce_loss,
    transe_loss,
    transe_triplet_loss,
    multihop_consistency_loss
)
from transformers import (
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback
)
from datasets import load_dataset


def unwrap_model(model):
    """Unwrap model from DDP wrapper if necessary"""
    if hasattr(model, 'module'):
        return model.module
    return model


class GradNormEarlyStoppingCallback(TrainerCallback):
    """
    Early stopping based on gradient norm for Stage 2 (TransE/KG)

    Stops training when:
    - grad_norm < threshold for patience consecutive logging steps
    - OR loss < threshold for patience consecutive logging steps

    Useful when Stage 2 converges too quickly (loss→0, grad_norm→0)
    """

    def __init__(self, grad_norm_threshold=1e-4, loss_threshold=1e-4, patience=10):
        self.grad_norm_threshold = grad_norm_threshold
        self.loss_threshold = loss_threshold
        self.patience = patience
        self.grad_norm_counter = 0
        self.loss_counter = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return

        # Check grad_norm
        if 'grad_norm' in logs:
            if logs['grad_norm'] < self.grad_norm_threshold:
                self.grad_norm_counter += 1
            else:
                self.grad_norm_counter = 0

        # Check loss
        if 'loss' in logs:
            if logs['loss'] < self.loss_threshold:
                self.loss_counter += 1
            else:
                self.loss_counter = 0

        # Stop if either counter exceeds patience
        if self.grad_norm_counter >= self.patience or self.loss_counter >= self.patience:
            print(f"\n⚠️  Early stopping triggered:")
            print(f"   - grad_norm < {self.grad_norm_threshold}: {self.grad_norm_counter} consecutive times")
            print(f"   - loss < {self.loss_threshold}: {self.loss_counter} consecutive times")
            print(f"   - Patience: {self.patience}")
            print(f"   Stage 2 has converged, stopping training early.")
            control.should_training_stop = True


class StepwiseCheckpointCallback(TrainerCallback):
    """
    Save checkpoints at specific training steps for step-wise analysis

    Usage:
        callback = StepwiseCheckpointCallback(
            checkpoint_steps=[200, 500, 860, 2000, 4300],
            output_dir="checkpoints/experiment",
            tokenizer=tokenizer,
            stage_name="stage1"
        )
    """

    def __init__(self, checkpoint_steps, output_dir, tokenizer, stage_name="stage1"):
        self.checkpoint_steps = set(checkpoint_steps)
        self.output_dir = Path(output_dir)
        self.tokenizer = tokenizer
        self.stage_name = stage_name
        self.saved_steps = set()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        current_step = state.global_step

        # Check if we should save at this step
        if current_step in self.checkpoint_steps and current_step not in self.saved_steps:
            print(f"\n📍 Saving stepwise checkpoint at step {current_step}")

            # Create checkpoint directory
            ckpt_dir = self.output_dir / f"{self.stage_name}_step{current_step}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)

            # Unwrap model from DDP if necessary
            unwrapped = unwrap_model(model)

            # Save model
            torch.save(unwrapped.state_dict(), ckpt_dir / "pytorch_model.bin")

            # Save tokenizer
            self.tokenizer.save_pretrained(ckpt_dir)

            # Save step info
            with open(ckpt_dir / "step_info.json", 'w') as f:
                json.dump({
                    'step': current_step,
                    'epoch': state.epoch,
                    'stage': self.stage_name
                }, f, indent=2)

            self.saved_steps.add(current_step)
            print(f"   ✓ Saved to: {ckpt_dir}")


class RCoAv3DataCollator:
    """Data collator for R-CoA v3 training"""

    def __init__(self, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, features):
        # Extract texts
        texts = [f['text'] for f in features]
        positives = [f['positive'] for f in features]
        negatives = [f['negative'] for f in features]

        # Tokenize
        text_inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        positive_inputs = self.tokenizer(
            positives,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        negative_inputs = self.tokenizer(
            negatives,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        batch = {
            'input_ids': text_inputs['input_ids'],
            'attention_mask': text_inputs['attention_mask'],
            'positive_input_ids': positive_inputs['input_ids'],
            'positive_attention_mask': positive_inputs['attention_mask'],
            'negative_input_ids': negative_inputs['input_ids'],
            'negative_attention_mask': negative_inputs['attention_mask'],
        }

        # Add KG relation info if available
        if 'kg_relation_id' in features[0]:
            import torch
            batch['kg_relation_id'] = torch.tensor([f['kg_relation_id'] for f in features], dtype=torch.long)

        return batch


class Stage1Trainer(Trainer):
    """
    Stage 1: Anchor Head Pre-training

    Only train anchor head with InfoNCE loss
    KG head is frozen (or not updated)
    """

    def __init__(self, temperature=0.07, diversity_weight=0.05, entropy_weight=0.05,
                 mu_weight=0.5, cov_weight=0.1, norm_weight=0.01, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.temperature = temperature
        self.diversity_weight = diversity_weight
        self.entropy_weight = entropy_weight
        self.mu_weight = mu_weight
        self.cov_weight = cov_weight
        self.norm_weight = norm_weight

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute InfoNCE loss for anchor head only

        Forward pass:
        - Chinese text → anchor_head → anchor_chinese
        - Korean text → anchor_head → anchor_korean
        - Loss: InfoNCE(anchor_chinese, anchor_korean) + anti-collapse terms
        """
        device = next(model.parameters()).device
        unwrapped_model = unwrap_model(model)

        # Get anchor embeddings
        anchor_chinese = unwrapped_model.get_anchor_embedding(
            inputs["input_ids"],
            inputs["attention_mask"]
        )

        anchor_korean = unwrapped_model.get_anchor_embedding(
            inputs["positive_input_ids"],
            inputs["positive_attention_mask"]
        )

        # InfoNCE loss with anti-collapse regularization
        loss = infonce_loss(
            anchor_chinese,
            anchor_korean,
            temperature=self.temperature,
            use_in_batch_negatives=True,
            diversity_weight=self.diversity_weight,
            entropy_weight=self.entropy_weight,
            mu_weight=self.mu_weight,
            cov_weight=self.cov_weight,
            norm_weight=self.norm_weight
        )

        if return_outputs:
            return (loss, {'loss': loss.item()})
        return loss


class Stage2Trainer(Trainer):
    """
    Stage 2: KG Head Training

    Train KG head with TransE loss
    Anchor head is frozen (loaded from stage 1)
    """

    def __init__(
        self,
        kg_triplets=None,
        relation_vocab=None,
        margin=1.0,
        use_category_proto=False,
        lambda_transe=1.0,
        lambda_category=0.1,
        relation_reg_weight=0.01,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.kg_triplets = kg_triplets or []
        self.relation_vocab = relation_vocab or {}
        self.margin = margin
        self.use_category_proto = use_category_proto
        self.lambda_transe = lambda_transe
        self.lambda_category = lambda_category
        self.relation_reg_weight = relation_reg_weight

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute TransE loss for KG head

        If KG triplets available:
            - Extract head, relation, tail entities
            - Get KG embeddings for each
            - Loss: ||head + relation - tail||

        Fallback: Category-based contrastive (like v2)
        """
        device = next(model.parameters()).device
        unwrapped_model = unwrap_model(model)
        loss_components = []
        losses = {}

        # Get KG embeddings
        text_kg_emb = unwrapped_model.get_kg_embedding(
            inputs["input_ids"],
            inputs["attention_mask"],
            enable_reasoning=False  # No reasoning during training
        )

        positive_kg_emb = unwrapped_model.get_kg_embedding(
            inputs["positive_input_ids"],
            inputs["positive_attention_mask"],
            enable_reasoning=False
        )

        # Fallback: Basic contrastive loss if no TransE
        # This ensures we always have a valid loss
        basic_loss = F.mse_loss(text_kg_emb, positive_kg_emb)
        loss_components.append(basic_loss * 0.1)
        losses['basic'] = basic_loss.item()

        # Option 1: True TransE (if triplets available)
        if 'kg_relation_id' in inputs:
            # Get relation embeddings
            relation_emb = unwrapped_model.relation_embeddings(inputs['kg_relation_id'])

            # Get tail embeddings (could be from negative samples)
            if 'negative_input_ids' in inputs:
                tail_neg_emb = unwrapped_model.get_kg_embedding(
                    inputs["negative_input_ids"],
                    inputs["negative_attention_mask"],
                    enable_reasoning=False
                )

                # Triplet loss: ||h + r - t+|| < ||h + r - t-|| + margin
                loss_transe = transe_triplet_loss(
                    text_kg_emb,  # head
                    relation_emb,
                    positive_kg_emb,  # tail+
                    tail_neg_emb,  # tail-
                    margin=self.margin
                )
            else:
                # Simple TransE: ||h + r - t|| with anti-trivialization
                loss_transe = transe_loss(
                    text_kg_emb,
                    relation_emb,
                    positive_kg_emb,
                    margin=self.margin,
                    relation_reg_weight=self.relation_reg_weight
                )

            loss_components.append(self.lambda_transe * loss_transe)
            losses['transe'] = loss_transe.item()

        # Option 2: Category-based auxiliary loss
        if self.use_category_proto and 'metadata_category_ids' in inputs:
            category_ids = inputs['metadata_category_ids']

            # Get category prototypes
            if unwrapped_model.category_prototypes is not None:
                category_proto = unwrapped_model.category_prototypes(category_ids)

                # Pull KG embeddings towards category prototypes
                category_loss = F.mse_loss(positive_kg_emb, category_proto)

                loss_components.append(self.lambda_category * category_loss)
                losses['category'] = category_loss.item()

        # Sum all loss components
        total_loss = sum(loss_components) if loss_components else torch.tensor(0.0, device=device)
        losses['total'] = total_loss.item()

        if return_outputs:
            return (total_loss, losses)
        return total_loss


class Stage3Trainer(Trainer):
    """
    Stage 3: Joint Fine-tuning

    Fine-tune both anchor and KG heads together
    - InfoNCE loss for anchor
    - TransE loss for KG
    - Optional: Multi-hop reasoning loss
    - Optional: Forgetting regularization
    """

    def __init__(
        self,
        temperature=0.07,
        margin=1.0,
        lambda_infonce=1.0,
        lambda_transe=1.0,
        lambda_multihop=0.1,
        lambda_forget=0.01,
        diversity_weight=0.05,
        entropy_weight=0.05,
        mu_weight=0.5,
        cov_weight=0.1,
        norm_weight=0.01,
        relation_reg_weight=0.01,
        old_model=None,  # For forgetting regularization
        kg_triplets=None,
        relation_vocab=None,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.temperature = temperature
        self.margin = margin
        self.lambda_infonce = lambda_infonce
        self.lambda_transe = lambda_transe
        self.lambda_multihop = lambda_multihop
        self.lambda_forget = lambda_forget
        self.diversity_weight = diversity_weight
        self.entropy_weight = entropy_weight
        self.mu_weight = mu_weight
        self.cov_weight = cov_weight
        self.norm_weight = norm_weight
        self.relation_reg_weight = relation_reg_weight
        self.old_model = old_model
        self.kg_triplets = kg_triplets
        self.relation_vocab = relation_vocab

        # Freeze old model for forgetting regularization
        if self.old_model is not None:
            for param in self.old_model.parameters():
                param.requires_grad = False
            self.old_model.eval()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute combined loss:
        - InfoNCE (anchor head)
        - TransE (KG head)
        - Multi-hop consistency (optional)
        - Forgetting penalty (optional)
        """
        device = next(model.parameters()).device
        unwrapped_model = unwrap_model(model)
        loss_components = []
        losses = {}

        # Part 1: InfoNCE for anchor head
        anchor_chinese = unwrapped_model.get_anchor_embedding(
            inputs["input_ids"],
            inputs["attention_mask"]
        )

        anchor_korean = unwrapped_model.get_anchor_embedding(
            inputs["positive_input_ids"],
            inputs["positive_attention_mask"]
        )

        loss_infonce = infonce_loss(
            anchor_chinese,
            anchor_korean,
            temperature=self.temperature,
            diversity_weight=self.diversity_weight,
            entropy_weight=self.entropy_weight,
            mu_weight=self.mu_weight,
            cov_weight=self.cov_weight,
            norm_weight=self.norm_weight
        )

        loss_components.append(self.lambda_infonce * loss_infonce)
        losses['infonce'] = loss_infonce.item()

        # Part 2: TransE for KG head
        kg_triplet = None
        if 'kg_relation_id' in inputs:
            kg_triplet = {'relation': inputs['kg_relation_id']}

        text_kg_emb = unwrapped_model.get_kg_embedding(
            inputs["input_ids"],
            inputs["attention_mask"],
            kg_triplet=kg_triplet,
            enable_reasoning=False
        )

        positive_kg_emb = unwrapped_model.get_kg_embedding(
            inputs["positive_input_ids"],
            inputs["positive_attention_mask"],
            kg_triplet=kg_triplet,
            enable_reasoning=False
        )

        if 'kg_relation_id' in inputs:
            relation_emb = unwrapped_model.relation_embeddings(inputs['kg_relation_id'])

            if 'negative_input_ids' in inputs:
                negative_kg_emb = unwrapped_model.get_kg_embedding(
                    inputs["negative_input_ids"],
                    inputs["negative_attention_mask"],
                    enable_reasoning=False
                )
                loss_transe = transe_triplet_loss(
                    text_kg_emb, relation_emb, positive_kg_emb, negative_kg_emb,
                    margin=self.margin
                )
            else:
                loss_transe = transe_loss(
                    text_kg_emb, relation_emb, positive_kg_emb,
                    margin=self.margin,
                    relation_reg_weight=self.relation_reg_weight
                )

            loss_components.append(self.lambda_transe * loss_transe)
            losses['transe'] = loss_transe.item()

        # Part 3: Multi-hop reasoning consistency (optional)
        if self.lambda_multihop > 0 and unwrapped_model.reasoning_layers is not None:
            # Apply reasoning and check consistency
            kg_reasoning_emb = unwrapped_model.get_kg_embedding(
                inputs["input_ids"],
                inputs["attention_mask"],
                kg_triplet=kg_triplet,
                enable_reasoning=True  # Enable reasoning
            )

            loss_multihop = multihop_consistency_loss(text_kg_emb, kg_reasoning_emb)
            loss_components.append(self.lambda_multihop * loss_multihop)
            losses['multihop'] = loss_multihop.item()

        # Part 4: Forgetting regularization (optional)
        if self.lambda_forget > 0 and self.old_model is not None:
            with torch.no_grad():
                old_anchor = self.old_model.get_anchor_embedding(
                    inputs["input_ids"],
                    inputs["attention_mask"]
                )

            # Distillation loss: keep anchor head similar to old model
            forget_loss = F.mse_loss(anchor_chinese, old_anchor.detach())
            loss_components.append(self.lambda_forget * forget_loss)
            losses['forget'] = forget_loss.item()

        # Sum all loss components
        total_loss = sum(loss_components) if loss_components else torch.tensor(0.0, device=device)
        losses['total'] = total_loss.item()

        if return_outputs:
            return (total_loss, losses)
        return total_loss


def load_config(config_path: str) -> Dict:
    """Load experiment config from YAML"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_stage_checkpoint(model, tokenizer, output_dir, stage_name):
    """Save model checkpoint for a specific stage"""
    stage_dir = Path(output_dir) / f"stage_{stage_name}"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Save model
    model.save_pretrained(stage_dir) if hasattr(model, 'save_pretrained') else torch.save(
        model.state_dict(),
        stage_dir / "pytorch_model.bin"
    )

    # Save tokenizer
    tokenizer.save_pretrained(stage_dir)

    print(f"✓ Saved {stage_name} checkpoint to {stage_dir}")
    return stage_dir


def main():
    parser = argparse.ArgumentParser(description="Train R-CoA v3 with staged training")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--stage", type=str, choices=['1', '2', '3', 'all'], default='all',
                       help="Which stage to run")
    parser.add_argument("--stage1_checkpoint", type=str, default=None,
                       help="Path to stage 1 checkpoint (for stage 2/3)")
    parser.add_argument("--stage2_checkpoint", type=str, default=None,
                       help="Path to stage 2 checkpoint (for stage 3)")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    print("="*70)
    print("R-CoA v3 Staged Training")
    print("="*70)
    print(f"Config: {args.config}")
    print(f"Stage: {args.stage}")

    # Setup paths
    experiment_name = config['experiment']['name']
    checkpoint_dir = Path(config['experiment']['checkpoint_dir'])
    results_dir = Path(config['experiment']['results_dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config['model']['base_model'])

    # Load data
    data_path = Path(config['data']['train_path'])
    dataset = load_dataset('json', data_files=str(data_path), split='train')

    print(f"\nDataset size: {len(dataset)}")

    # Training arguments
    training_config = config['training']

    # Stage 1: Anchor Head Pre-training
    if args.stage in ['1', 'all']:
        print("\n" + "="*70)
        print("STAGE 1: Anchor Head Pre-training (InfoNCE)")
        print("="*70)

        # Create model
        model = create_rcoa_v3_model(
            base_model_name=config['model']['base_model'],
            projection_dim=config['model']['projection_dim'],
            dropout=config['model']['dropout'],
            freeze_encoder=config['model'].get('freeze_encoder', True),
            use_lora=config['model'].get('use_lora', True),
            lora_r=config['model'].get('lora_r', 8),
            lora_alpha=config['model'].get('lora_alpha', 16),
            num_relations=len(config.get('relation_vocab', {}).get('relations', [])) or 5,
            enable_multihop=False  # Disable for stage 1
        )

        # Freeze KG head during stage 1
        for param in model.kg_head.parameters():
            param.requires_grad = False

        training_args = TrainingArguments(
            output_dir=str(checkpoint_dir / "stage1"),
            num_train_epochs=config['training'].get('stage1_epochs', 3),
            per_device_train_batch_size=training_config['batch_size'],
            gradient_accumulation_steps=training_config.get('gradient_accumulation_steps', 1),
            learning_rate=training_config.get('learning_rate', 2e-5),
            warmup_steps=training_config.get('warmup_steps', 500),
            logging_steps=training_config.get('logging_steps', 100),
            save_steps=training_config.get('save_steps', 500),
            fp16=training_config.get('fp16', True),
            dataloader_num_workers=training_config.get('num_workers', 4),
            remove_unused_columns=False,
            report_to="none"
        )

        # Create stepwise checkpoint callback if specified
        callbacks = []
        if training_config.get('stepwise_checkpoints'):
            stepwise_callback = StepwiseCheckpointCallback(
                checkpoint_steps=training_config['stepwise_checkpoints'],
                output_dir=checkpoint_dir,
                tokenizer=tokenizer,
                stage_name="stage1_anchor"
            )
            callbacks.append(stepwise_callback)
            print(f"📍 Stepwise checkpoints enabled: {training_config['stepwise_checkpoints']}")

        trainer = Stage1Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            tokenizer=tokenizer,
            data_collator=RCoAv3DataCollator(tokenizer),
            temperature=training_config.get('temperature', 0.07),
            diversity_weight=training_config.get('diversity_weight', 0.05),
            entropy_weight=training_config.get('entropy_weight', 0.05),
            mu_weight=training_config.get('mu_weight', 0.5),
            cov_weight=training_config.get('cov_weight', 0.1),
            norm_weight=training_config.get('norm_weight', 0.01),
            callbacks=callbacks if callbacks else None
        )

        trainer.train()

        # Save stage 1 checkpoint
        stage1_path = save_stage_checkpoint(model, tokenizer, checkpoint_dir, "1_anchor")
        args.stage1_checkpoint = str(stage1_path)

    # Stage 2: KG Head Training
    if args.stage in ['2', 'all']:
        print("\n" + "="*70)
        print("STAGE 2: KG Head Training (TransE)")
        print("="*70)

        # Load stage 1 checkpoint if not continuing from stage 1
        if args.stage == '2':
            if args.stage1_checkpoint:
                print(f"Loading stage 1 checkpoint from {args.stage1_checkpoint}")
                model = create_rcoa_v3_model(
                    base_model_name=config['model']['base_model'],
                    **config['model']
                )
                # Load weights...
                # (implementation depends on save format)
            else:
                # Create fresh model for KG-only training
                print("Creating fresh model for stage 2 (KG-only)")
                model = create_rcoa_v3_model(
                    base_model_name=config['model']['base_model'],
                    projection_dim=config['model']['projection_dim'],
                    dropout=config['model']['dropout'],
                    freeze_encoder=config['model'].get('freeze_encoder', True),
                    use_lora=config['model'].get('use_lora', True),
                    lora_r=config['model'].get('lora_r', 8),
                    lora_alpha=config['model'].get('lora_alpha', 16),
                    num_relations=len(config.get('relation_vocab', {}).get('relations', [])) or 5,
                    enable_multihop=config['model'].get('enable_multihop', False)
                )

        # Freeze anchor head during stage 2
        for param in model.anchor_head.parameters():
            param.requires_grad = False

        # Unfreeze KG head
        for param in model.kg_head.parameters():
            param.requires_grad = True

        training_args = TrainingArguments(
            output_dir=str(checkpoint_dir / "stage2"),
            num_train_epochs=config['training'].get('stage2_epochs', 3),
            per_device_train_batch_size=training_config['batch_size'],
            gradient_accumulation_steps=training_config.get('gradient_accumulation_steps', 1),
            learning_rate=training_config.get('learning_rate', 2e-5),
            warmup_steps=training_config.get('warmup_steps', 500),
            logging_steps=training_config.get('logging_steps', 100),
            save_steps=training_config.get('save_steps', 500),
            fp16=training_config.get('fp16', True),
            dataloader_num_workers=training_config.get('num_workers', 4),
            remove_unused_columns=False,
            report_to="none"
        )

        # Create early stopping callback for Stage 2
        early_stop_callback = GradNormEarlyStoppingCallback(
            grad_norm_threshold=config['training'].get('stage2_early_stop_grad_threshold', 1e-4),
            loss_threshold=config['training'].get('stage2_early_stop_loss_threshold', 1e-4),
            patience=config['training'].get('stage2_early_stop_patience', 10)
        )

        trainer = Stage2Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            tokenizer=tokenizer,
            data_collator=RCoAv3DataCollator(tokenizer),
            margin=config['training'].get('margin', 1.0),
            lambda_transe=config['model'].get('lambda_transe', 1.0),
            relation_reg_weight=config['training'].get('relation_reg_weight', 0.01),
            callbacks=[early_stop_callback]
        )

        trainer.train()

        # Save stage 2 checkpoint
        stage2_path = save_stage_checkpoint(model, tokenizer, checkpoint_dir, "2_kg")
        args.stage2_checkpoint = str(stage2_path)

    # Stage 3: Joint Fine-tuning
    if args.stage in ['3', 'all']:
        print("\n" + "="*70)
        print("STAGE 3: Joint Fine-tuning (Both heads)")
        print("="*70)

        # Load model from Stage 2 checkpoint if starting from Stage 3
        if args.stage == '3':
            # Determine stage 2 checkpoint path
            stage2_ckpt = getattr(args, 'stage2_checkpoint', None)
            if stage2_ckpt is None:
                stage2_ckpt = checkpoint_dir / "stage_2_kg"
                if not stage2_ckpt.exists():
                    raise FileNotFoundError(f"Stage 2 checkpoint not found at {stage2_ckpt}")

            print(f"Loading model from Stage 2 checkpoint: {stage2_ckpt}")
            # Create new model with same config
            model = create_rcoa_v3_model(
                base_model_name=config['model']['base_model'],
                projection_dim=config['model']['projection_dim'],
                dropout=config['model']['dropout'],
                freeze_encoder=config['model'].get('freeze_encoder', True),
                use_lora=config['model'].get('use_lora', True),
                lora_r=config['model'].get('lora_r', 8),
                lora_alpha=config['model'].get('lora_alpha', 16),
                num_relations=len(config.get('relation_vocab', {}).get('relations', [])) or 5,
                enable_multihop=config['model'].get('enable_multihop', False)
            )
            # Load weights from checkpoint
            checkpoint_path = stage2_ckpt / "pytorch_model.bin"
            if checkpoint_path.exists():
                print(f"Loading weights from {checkpoint_path}")
                state_dict = torch.load(checkpoint_path, map_location='cpu')
                # Use strict=False to allow missing keys (e.g., reasoning_layers)
                missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
                if missing_keys:
                    print(f"⚠ Missing keys (will use initialized weights): {missing_keys[:5]}...")
                if unexpected_keys:
                    print(f"⚠ Unexpected keys: {unexpected_keys[:5]}...")
            else:
                raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(stage2_ckpt)

        # Unfreeze both heads
        for param in model.anchor_head.parameters():
            param.requires_grad = True
        for param in model.kg_head.parameters():
            param.requires_grad = True

        # Enable multi-hop reasoning
        if model.reasoning_layers is not None:
            for param in model.reasoning_layers.parameters():
                param.requires_grad = True

        training_args = TrainingArguments(
            output_dir=str(checkpoint_dir / "stage3"),
            num_train_epochs=config['training'].get('stage3_epochs', 2),
            per_device_train_batch_size=training_config['batch_size'],
            gradient_accumulation_steps=training_config.get('gradient_accumulation_steps', 1),
            learning_rate=training_config.get('learning_rate', 1e-5) * 0.5,  # Smaller LR
            warmup_steps=training_config.get('warmup_steps', 200),
            logging_steps=training_config.get('logging_steps', 100),
            save_steps=training_config.get('save_steps', 500),
            fp16=training_config.get('fp16', True),
            dataloader_num_workers=training_config.get('num_workers', 4),
            remove_unused_columns=False,
            report_to="none"
        )

        trainer = Stage3Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            tokenizer=tokenizer,
            data_collator=RCoAv3DataCollator(tokenizer),
            temperature=training_config.get('temperature', 0.07),
            margin=training_config.get('margin', 1.0),
            lambda_infonce=config['model'].get('lambda_infonce', 1.0),
            lambda_transe=config['model'].get('lambda_transe', 1.0),
            lambda_multihop=config['model'].get('lambda_multihop', 0.1),
            lambda_forget=config['model'].get('lambda_forget', 0.01),
            diversity_weight=training_config.get('diversity_weight', 0.05),
            entropy_weight=training_config.get('entropy_weight', 0.05),
            mu_weight=training_config.get('mu_weight', 0.5),
            cov_weight=training_config.get('cov_weight', 0.1),
            norm_weight=training_config.get('norm_weight', 0.01),
            relation_reg_weight=training_config.get('relation_reg_weight', 0.01)
        )

        trainer.train()

        # Save final model
        final_path = save_stage_checkpoint(model, tokenizer, checkpoint_dir, "3_final")

        print(f"\n✓ Training complete! Final model saved to {final_path}")

    print("\n" + "="*70)
    print("R-CoA v3 Training Complete")
    print("="*70)


if __name__ == "__main__":
    main()
