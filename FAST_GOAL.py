import torch
torch.cuda.empty_cache()
import os
import json
import argparse
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
import lightning as L
import transformers
import torch.nn.functional as F
import shutil
import time
import numpy as np
from utils.func import *
from utils.transforms import *
from deepspeed.utils.zero_to_fp32 import convert_zero_checkpoint_to_fp32_state_dict
import shutil
import math
import random
import wandb

torch.autograd.set_detect_anomaly(True)  # Enable anomaly detection

def clip_loss(sim):
    gt = torch.arange(len(sim), dtype=torch.long, device=sim.device)
    return (torch.nn.CrossEntropyLoss()(sim, gt) + torch.nn.CrossEntropyLoss()(sim.t(), gt)) / 2.0

def batch_align(fabric, x):
    x = fabric.all_gather(x, sync_grads=True)
    return x.view(x.shape[0]*x.shape[1], -1)

def get_patch_tokens_from_bbox(patch_tokens, bbox, b, original_image_size, image_size=224, patch_size=16):
    # Get original dimensions from actual image size
    org_width, org_height = original_image_size
    
    # Scale coordinates to image_size
    x1 = int(round(bbox['x1'][b].item() * image_size / org_width))
    y1 = int(round(bbox['y1'][b].item() * image_size / org_height))
    x2 = int(round(bbox['x2'][b].item() * image_size / org_width))
    y2 = int(round(bbox['y2'][b].item() * image_size / org_height))
    
    # Ensure coordinates are within image bounds
    x1 = max(0, min(x1, image_size-1))
    y1 = max(0, min(y1, image_size-1))
    x2 = max(0, min(x2, image_size))
    y2 = max(0, min(y2, image_size))
    
    # Convert to patch indices (include any patch that the bbox touches)
    patch_x1 = x1 // patch_size
    patch_y1 = y1 // patch_size
    patch_x2 = (x2 + patch_size - 1) // patch_size
    patch_y2 = (y2 + patch_size - 1) // patch_size
    
    # Get indices of patches
    num_patches = (image_size // patch_size)
    indices = []
    for i in range(patch_y1, patch_y2):
        for j in range(patch_x1, patch_x2):
            indices.append(i * num_patches + j + 1)
    
    # Extract and pool relevant patch tokens
    relevant_tokens = patch_tokens[:, indices, :]
    pooled_tokens = torch.mean(relevant_tokens, dim=1)
    
    return pooled_tokens

def get_text_tokens_from_segment(text_tokens, org_text, seg_text, processor):
    """
    Args:
        text_tokens: (B, L, D) tensor of text tokens - original text의 전체 토큰
        org_text: original text string
        seg_text: segment text string
        processor: CLIP processor
    Returns:
        pooled_tokens: (B, D) tensor of pooled text tokens from the relevant segment
    """
    # 텍스트 전처리
    org_text = ' '.join(org_text.split()).strip()
    seg_text = ' '.join(seg_text.split()).strip()

    # org_text를 문장 단위로 분리
    sentences = org_text.split('.')
    sentences = [s.strip() for s in sentences if s.strip()]

    # seg_text 위치 찾기
    seg_pos = org_text.find(seg_text)
    current_pos = 0
    sent_idx = -1

    # 문장 단위로 위치 찾기
    for i, sent in enumerate(sentences):
        sent = sent.strip()
        if sent == seg_text:
            seg_pos = current_pos
            sent_idx = i
            break
        current_pos += len(sent) + 2

    assert seg_pos != -1, f"Segment text not found in original text"

    # segment 텍스트의 토큰화
    seg_tokens = processor(text=seg_text,
                         return_tensors="pt",
                         padding=False,
                         truncation=False)
    seg_token_length = len(seg_tokens.input_ids[0]) - 2  # CLS, EOS 토큰 제외

    if sent_idx != -1:
        # 문장 위치를 기반으로 토큰 인덱스 계산
        text_before = '. '.join(sentences[:sent_idx]) + ('. ' if sent_idx > 0 else '')
        tokens_before = processor(text=text_before,
                                return_tensors="pt",
                                padding=False,
                                truncation=False)
        start_idx = len(tokens_before.input_ids[0])
    else:
        # 문자열 위치 기반으로 토큰 인덱스 계산
        text_before = org_text[:seg_pos]
        tokens_before = processor(text=text_before,
                                return_tensors="pt",
                                padding=False,
                                truncation=False)
        start_idx = len(tokens_before.input_ids[0])

    # 최대 토큰 길이를 고려한 범위 조정
    max_length = text_tokens.shape[1]  # 248
    if start_idx >= max_length:
        # segment가 최대 길이를 넘어선 위치에 있는 경우,
        # segment 길이만큼의 공간을 확보하여 뒤에서부터 토큰 추출
        end_idx = max_length - 1
        start_idx = max(1, end_idx - seg_token_length)  # 1은 CLS 토큰 다음부터 시작
    else:
        # 정상적인 범위 내에 있는 경우
        end_idx = min(start_idx + seg_token_length, max_length - 1)

    # 토큰 추출
    relevant_tokens = text_tokens[:, start_idx:end_idx, :]

    # 추출된 토큰이 없는 경우 처리
    if relevant_tokens.shape[1] == 0:
        # Fallback: 시작 부분의 토큰 사용
        relevant_tokens = text_tokens[:, 1:min(1 + seg_token_length, max_length), :]

    # Pool tokens
    pooled_tokens = torch.mean(relevant_tokens, dim=1)

    return pooled_tokens

class DLoader(Dataset):
    def __init__(self, data_list, processor, new_max_token):
        self.data_list = data_list
        self.processor = processor
        self.new_max_token = new_max_token

    def __len__(self):
        return len(self.data_list)
    
    def _load_image(self, name):
        img = Image.open(name).convert("RGB")
        return img, img.size  # 원본 이미지 크기도 반환
    
    def _crop_image_from_bbox(self, image, bbox):
        """원본 이미지에서 bbox 정보를 사용해 seg 이미지를 crop"""
        x1 = int(bbox['x1'])
        y1 = int(bbox['y1'])
        x2 = int(bbox['x2'])
        y2 = int(bbox['y2'])
        
        # bbox 좌표가 이미지 범위를 벗어나지 않도록 클리핑
        width, height = image.size
        x1 = max(0, min(x1, width))
        y1 = max(0, min(y1, height))
        x2 = max(x1, min(x2, width))
        y2 = max(y1, min(y2, height))
        
        # 이미지 crop
        cropped_image = image.crop((x1, y1, x2, y2))
        return cropped_image
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        item = self.data_list[idx]
        org_image, org_image_size = self._load_image(item["original_filename"])  # 원본 이미지 크기 가져오기
        org_caption = item["original_caption"]
        
        # Always select the segment with the highest similarity score
        segment = max(item["segment"], key=lambda x: x["similarity_score"])
        
        # 기존: seg_image = self._load_image(segment["filename"])[0]
        # 수정: bbox 정보를 사용해 원본 이미지에서 crop
        bbox = segment["bbox_coordinates"]
        seg_image = self._crop_image_from_bbox(org_image, bbox)
        
        seg_caption = segment["caption"]

        org_data = self.processor(images=org_image, text=org_caption, return_tensors="pt", 
                                truncation=True, padding="max_length", max_length=self.new_max_token)
        seg_data = self.processor(images=seg_image, text=seg_caption, return_tensors="pt",
                                truncation=True, padding="max_length", max_length=self.new_max_token)

        return (org_data.pixel_values[0], org_data.input_ids[0], 
                seg_data.pixel_values[0], seg_data.input_ids[0],
                bbox, org_caption, seg_caption, org_image_size,
                item["original_filename"], segment["filename"])

def print_model_structure(model, processor):
    """Print the model structure to understand layer names"""
    print("\n=== Model Structure ===")
    print("Type:", type(model))
    
    # Print vision model layers
    print("\n--- Vision Model Layers ---")
    for name, module in model.vision_model.named_modules():
        if len(list(module.children())) == 0:  # leaf modules
            print(f"{name}: {module.__class__.__name__}")
    
    # Print text model layers
    print("\n--- Text Model Layers ---")
    for name, module in model.text_model.named_modules():
        if len(list(module.children())) == 0:  # leaf modules
            print(f"{name}: {module.__class__.__name__}")
    
    # Print projection layers
    print("\n--- Projection Layers ---")
    print(f"visual_projection: {model.visual_projection}")
    print(f"text_projection: {model.text_projection}")

def main(args):
    fabric = L.Fabric(
        accelerator="cuda", 
        devices=args.world_size,
        strategy="ddp",
        precision="bf16"
    )

    fabric.launch()
    fabric.seed_everything(1337 + fabric.global_rank)

    # Initialize wandb only on the main process
    if fabric.global_rank == 0:
        wandb.init(project="CLIP_Training_real", config=args)
        os.makedirs(args.output_dir, exist_ok=True)

    with open(args.dataset) as f:
        train_list = json.load(f)
    
    with fabric.device:
        processor = transformers.AutoProcessor.from_pretrained(args.model)
        model = transformers.CLIPModel.from_pretrained(args.model)
        longclip_pos_embeddings(model, args.new_max_token)
        
        # Print model structure to understand layer names
        if fabric.global_rank == 0 and args.print_model_structure:
            print_model_structure(model, processor)
        
        # Print trainable parameters info
        print_trainable_parameters(fabric, model)

    dataset_train = DLoader(train_list, processor, args.new_max_token)
    
    # DataLoader will be automatically distributed by Lightning Fabric
    train_loader = torch.utils.data.DataLoader(
        dataset_train, batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
        shuffle=True,  # Fabric will replace this with DistributedSampler
    )

    train_loader = fabric.setup_dataloaders(train_loader)
    
    if fabric.global_rank == 0:
        print(f"Total training samples: {len(dataset_train)}")
        print(f"Samples per GPU per epoch: {len(train_loader) * args.batch_size}")
        print(f"Total iterations per epoch: {len(train_loader)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.init_lr, weight_decay=args.weight_decay)
    model, optimizer = fabric.setup(model, optimizer)
    
    train(fabric, model, optimizer, train_loader, processor, args)
    
def train(fabric: L.Fabric, model: torch.nn.Module, optimizer: torch.optim.Optimizer, train_loader, processor, args) -> None:
    """
    Multi-GPU training function with efficient distributed contrastive loss computation.
    
    With batch_size=32 and world_size=4:
    - Each GPU processes 32 samples
    - Total effective batch size is 128
    - Contrastive loss is computed over the full 128x128 similarity matrix
    - But each GPU only computes gradients for its local 32 samples
    """
    iter = 0
    total_iter = len(train_loader) * args.epochs
    
    # MSE Loss 정의
    mse_loss = torch.nn.MSELoss()
    
    if fabric.global_rank == 0:
        print(f"Training with effective batch size: {args.batch_size * fabric.world_size * args.gradient_accumulation_steps}")
        print(f"Each GPU processes: {args.batch_size} samples")
        print(f"Gradient accumulation steps: {args.gradient_accumulation_steps}")
        print(f"Total GPUs: {fabric.world_size}")
    
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        epoch_loss_org = 0.0
        epoch_loss_seg = 0.0
        epoch_loss_patch = 0.0
        epoch_loss_text = 0.0
        
        for i, samples in enumerate(train_loader):
            # Cosine LR
            lr = (args.init_lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * iter / total_iter)) + args.min_lr
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            org_image, org_text, seg_image, seg_text, bbox, org_caption, seg_caption, org_image_sizes, org_image_paths, seg_image_paths = samples
            # Get all embeddings including patch tokens and sequence tokens
            outputs = model(pixel_values=torch.cat((org_image, seg_image), dim=0),
                        input_ids=torch.cat((org_text, seg_text), dim=0),
                        output_hidden_states=True)
            # Split embeddings for org and seg
            batch_size = org_image.shape[0]
            org_image_embeds, seg_image_embeds = outputs.image_embeds[:batch_size], outputs.image_embeds[batch_size:]
            org_text_embeds, seg_text_embeds = outputs.text_embeds[:batch_size], outputs.text_embeds[batch_size:]

            # Get patch tokens and text tokens from the last hidden states
            all_patch_tokens = outputs.vision_model_output.hidden_states[-1]  # (2B, N, D)
            all_text_tokens = outputs.text_model_output.hidden_states[-1]     # (2B, L, D)
            
            org_patch_tokens = all_patch_tokens[:batch_size]  # (B, N, D)
            org_text_tokens = all_text_tokens[:batch_size]    # (B, L, D)
            
            if fabric.global_rank == 0 and i == 0:  # Print only once
                print("org_patch_tokens", org_patch_tokens.shape)
            # Original CLIP loss
            # 각각 정규화하고 batch_align
            eps = 1e-8
            x_i_org = batch_align(fabric, F.normalize(org_image_embeds + eps))
            x_i_seg = batch_align(fabric, F.normalize(seg_image_embeds + eps))
            x_t_org = batch_align(fabric, F.normalize(org_text_embeds + eps))
            x_t_seg = batch_align(fabric, F.normalize(seg_text_embeds + eps))
            
            # org 데이터에 대한 유사도 계산 및 loss 계산
            logit_scale = model.logit_scale.exp()
            sim_org = logit_scale * x_i_org @ x_t_org.t()
            loss_org = clip_loss(sim_org)
            
            # seg 데이터에 대한 유사도 계산 및 loss 계산
            sim_seg = logit_scale * x_i_seg @ x_t_seg.t()
            loss_seg = clip_loss(sim_seg)
            
            # Compute patch-level alignment loss using batch_align
            patch_pooled = []
            for b in range(batch_size):
                # org_image_sizes는 [width_tensor, height_tensor] 형태로 변환됨
                # 원래 형태: (width, height) 튜플
                img_width = org_image_sizes[0][b].item()  # width tensor에서 b번째 요소
                img_height = org_image_sizes[1][b].item()  # height tensor에서 b번째 요소
                img_size = (img_width, img_height)
                    
                pooled = get_patch_tokens_from_bbox(org_patch_tokens[b:b+1], 
                                                bbox, 
                                                b,
                                                img_size,  
                                                image_size=args.image_size, 
                                                patch_size=16)
                patch_pooled.append(pooled)

            patch_pooled = torch.cat(patch_pooled, dim=0)
            patch_pooled = model.vision_model.post_layernorm(patch_pooled)
            patch_pooled = model.visual_projection(patch_pooled)
            patch_pooled_norm = F.normalize(patch_pooled + eps, dim=-1)
            
            # Use batch_align for distributed patch alignment
            all_patch_pooled = batch_align(fabric, patch_pooled_norm)
            all_seg_image_embeds = batch_align(fabric, F.normalize(seg_image_embeds + eps))
            
            # Compute patch alignment loss with cosine similarity directly
            sim_patch = all_patch_pooled @ all_seg_image_embeds.t()
            
            # Get diagonal elements for this GPU's batch
            rank = fabric.global_rank
            world_size = fabric.world_size
            local_batch_size = batch_size
            start_idx = rank * local_batch_size
            end_idx = (rank + 1) * local_batch_size
            
            patch_diag = torch.diag(sim_patch)[start_idx:end_idx]
            loss_patch = mse_loss(patch_diag, torch.ones_like(patch_diag))
            
            # Compute text-level alignment loss using batch_align
            text_pooled = []
            for b in range(batch_size):
                pooled = get_text_tokens_from_segment(org_text_tokens[b:b+1], 
                                                    org_caption[b], 
                                                    seg_caption[b],
                                                    processor)
                text_pooled.append(pooled)
            text_pooled = torch.cat(text_pooled, dim=0)
            
            text_pooled = model.text_model.final_layer_norm(text_pooled)
            text_pooled = model.text_projection(text_pooled)
            text_pooled_norm = F.normalize(text_pooled + eps, dim=-1)
            
            # Use batch_align for distributed text alignment
            all_text_pooled = batch_align(fabric, text_pooled_norm)
            all_seg_text_embeds = batch_align(fabric, F.normalize(seg_text_embeds + eps))
            
            # Compute text alignment loss with cosine similarity directly
            sim_text = all_text_pooled @ all_seg_text_embeds.t()
            
            # Get diagonal elements for this GPU's batch
            text_diag = torch.diag(sim_text)[start_idx:end_idx]
            loss_text = mse_loss(text_diag, torch.ones_like(text_diag))
            
            # Total loss
            loss = loss_org + 0.5 * loss_seg + loss_patch + loss_text
            
            # Scale loss for gradient accumulation
            loss = loss / args.gradient_accumulation_steps
            
            # Gather losses from all GPUs for accurate logging
            # This creates a tensor with losses from all GPUs
            all_losses = fabric.all_gather(loss.unsqueeze(0))
            mean_loss = all_losses.mean().item()
            
            all_loss_org = fabric.all_gather(loss_org.unsqueeze(0)).mean().item()
            all_loss_seg = fabric.all_gather(loss_seg.unsqueeze(0)).mean().item()
            all_loss_patch = fabric.all_gather(loss_patch.unsqueeze(0)).mean().item()
            all_loss_text = fabric.all_gather(loss_text.unsqueeze(0)).mean().item()
            
            epoch_loss += mean_loss * args.gradient_accumulation_steps
            epoch_loss_org += all_loss_org
            epoch_loss_seg += all_loss_seg
            epoch_loss_patch += all_loss_patch
            epoch_loss_text += all_loss_text
            
            fabric.backward(loss)
            
            # Gradient accumulation
            if (i + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
            
            if fabric.global_rank == 0:
                wandb.log({
                    "iter": iter,
                    "lr": lr,
                    "loss": mean_loss * args.gradient_accumulation_steps,
                    "loss_org": all_loss_org,
                    "loss_seg": all_loss_seg,
                    "loss_patch": all_loss_patch,
                    "loss_text": all_loss_text,
                    "epoch": epoch,
                    "progress": (iter / total_iter) * 100,
                    "batch_size": args.batch_size,
                    "effective_batch_size": args.batch_size * fabric.world_size * args.gradient_accumulation_steps,
                    "gradient_accumulation_steps": args.gradient_accumulation_steps,
                    "world_size": fabric.world_size,
                    "logit_scale": logit_scale.item(),
                    "patch_similarity": patch_diag.mean().item(),  # 평균 패치 유사도
                    "text_similarity": text_diag.mean().item(),    # 평균 텍스트 유사도
                })
            
            if iter % 1 == 0:  # Print every iteration
                fabric.print(f"[Rank {fabric.global_rank}] epoch {epoch} iter {iter} ({(iter/total_iter)*100:.4f}%) lr {lr:.6f} "
                            f"loss {mean_loss * args.gradient_accumulation_steps:.4f} (org: {all_loss_org:.4f}, seg: {all_loss_seg:.4f}, "
                            f"patch: {all_loss_patch:.4f}, text: {all_loss_text:.4f}) "
                            f"patch_sim: {patch_diag.mean().item():.4f}, text_sim: {text_diag.mean().item():.4f}")
            iter += 1
            
        # Calculate and log epoch averages
        avg_epoch_loss = epoch_loss / len(train_loader)
        avg_epoch_loss_org = epoch_loss_org / len(train_loader)
        avg_epoch_loss_seg = epoch_loss_seg / len(train_loader)
        avg_epoch_loss_patch = epoch_loss_patch / len(train_loader)
        avg_epoch_loss_text = epoch_loss_text / len(train_loader)
        
        if fabric.global_rank == 0:
            wandb.log({
                "epoch": epoch,
                "avg_epoch_loss": avg_epoch_loss,
                "avg_epoch_loss_org": avg_epoch_loss_org,
                "avg_epoch_loss_seg": avg_epoch_loss_seg,
                "avg_epoch_loss_patch": avg_epoch_loss_patch,
                "avg_epoch_loss_text": avg_epoch_loss_text,
            })
            
        # Save model weights
        if (epoch + 1) % 1 == 0:
            save_path = os.path.join(args.output_dir, 
                                   f"GOAL_{os.path.splitext(os.path.basename(args.model))[0]}_"
                                   f"{os.path.splitext(os.path.basename(args.dataset))[0]}_{epoch+1}_{args.image_size}")
            
            fabric.barrier()
            if fabric.global_rank == 0:
                # Save model and processor
                model.save_pretrained(save_path)
                processor.save_pretrained(save_path)
                fabric.print(f"Model saved to {save_path}")
                
                # Optionally save the full model state dict as well
                full_save_path = save_path + "_full.pth"
                model_state_dict = model.state_dict()
                cpu_state_dict = {k: v.cpu() for k, v in model_state_dict.items()}
                torch.save(cpu_state_dict, full_save_path)
                fabric.print(f"Full model state dict saved to {full_save_path}")
            fabric.barrier()
        

def get_args_parser():
    parser = argparse.ArgumentParser('CLIP Training', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU')
    parser.add_argument('--gradient_accumulation_steps', default=1, type=int,
                        help='Number of gradient accumulation steps')
    parser.add_argument('--epochs', default=10, type=int)
    parser.add_argument('--image_size', default=224, type=int)
    parser.add_argument('--new_max_token', default=248, type=int)
    parser.add_argument('--dataset', default='datasets/GLIT_100k.json', type=str)
    parser.add_argument('--model', default='openai/clip-vit-base-patch16', type=str)
    parser.add_argument('--weight_decay', type=float, default=0.05) 
    parser.add_argument('--init_lr', type=float, default=5e-6, metavar='LR')
    parser.add_argument('--min_lr', type=float, default=0, metavar='LR')
    parser.add_argument('--output_dir', default='finetune_out_GLIT_100k/goal_bbox_local_token_align_batch256_only_max_pair_base16_patch16',
                        help='path where to save, empty for no saving')
    parser.add_argument('--save_interval', default=1, type=int)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.add_argument('--wandb_project', type=str, default='CLIP_Training', help='wandb project name')
    parser.add_argument('--print_model_structure', action='store_true', 
                        help='Print model structure to understand layer names')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=4, type=int,
                        help='number of distributed processes')

    return parser

if __name__ == "__main__":
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)