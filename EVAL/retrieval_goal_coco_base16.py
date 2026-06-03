import json
import argparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import sys
from pathlib import Path
import lightning as L
import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from PIL import Image
import torch.nn.functional as F

# Hyperparameters
micro_batch_size = 32
devices = 1
num_workers = 1

def load_model(base_model_name, checkpoint_path=None):
    """
    모델을 로드하는 함수
    Args:
        base_model_name: CLIP 모델 이름
        checkpoint_path: 학습된 가중치 경로 (없으면 pretrained 사용)
    """
    # 기본 CLIP 모델 로드
    model = transformers.AutoModel.from_pretrained(base_model_name).bfloat16()
    
    # checkpoint가 제공된 경우에만 학습된 가중치 로드
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        print(f"Loading weights from checkpoint: {checkpoint_path}")
        # 학습된 가중치 로드
        trained_state_dict = torch.load(checkpoint_path)
        
        # Position embedding 관련 키 찾기
        pos_embed_key = 'text_model.embeddings.position_embedding.weight'
        position_related_keys = [
            'text_model.embeddings.position_embedding.weight',
            'text_model.embeddings.position_ids'
        ]
        
        # Position embedding 제외한 가중치만 업데이트
        current_state_dict = model.state_dict()
        for key in current_state_dict.keys():
            if not any(pos_key in key for pos_key in position_related_keys):
                if key in trained_state_dict:
                    current_state_dict[key] = trained_state_dict[key]
        
        # 모델 가중치 업데이트
        missing_keys, unexpected_keys = model.load_state_dict(current_state_dict, strict=False)
        
        if len(missing_keys) > 0:
            print(f"Missing keys: {missing_keys}")
        if len(unexpected_keys) > 0:
            print(f"Unexpected keys: {unexpected_keys}")
            
        # position embedding 크기 확인
        pos_embed_size = model.text_model.embeddings.position_embedding.weight.size(0)
        print(f"Position embedding size: {pos_embed_size}")
    else:
        print("Using pretrained CLIP weights")
    
    return model

class QueryLoader(Dataset):
    def __init__(self, data_list, processor):
        self.data_list = data_list
        self.processor = processor
        self.total_captions = sum(len(item["caption"]) for item in data_list)
        self.caption_starts = []
        current = 0
        for item in data_list:
            self.caption_starts.append(current)
            current += len(item["caption"])

    def __len__(self):
        return len(self.data_list)
    
    def _load_image(self, id: int):
        return Image.open(self.data_list[id]["filename"]).convert("RGB")

    def _load_target(self, id: int):
        return self.data_list[id]["caption"]
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        image = self._load_image(idx)
        captions = self._load_target(idx)
        
        processed_captions = []
        for caption in captions:
            data = self.processor(
                images=image, 
                text=caption, 
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=77  # 명시적으로 77로 설정
            )
            processed_captions.append(data.input_ids[0])
        
        image_data = self.processor(images=image, return_tensors="pt")
        
        return {
            'image': image_data.pixel_values[0],
            'text': torch.stack(processed_captions),
            'num_captions': len(captions)
        }

def collate_fn(batch):
    images = torch.stack([item['image'] for item in batch])
    texts = torch.cat([item['text'] for item in batch])
    num_captions = [item['num_captions'] for item in batch]
    return images, texts, num_captions

def main(args):
    fabric = L.Fabric(
        accelerator="cuda", 
        devices=devices,
        precision="bf16-mixed"
    )
    fabric.launch()
    fabric.seed_everything(1337 + fabric.global_rank)

    if args.model=='L-336':
        model_name = 'openai/clip-vit-large-patch14-336'
    elif args.model=='L':
        model_name = 'openai/clip-vit-large-patch14'
    elif args.model=='B':
        model_name = 'openai/clip-vit-base-patch16'
    elif args.model=='G':
        model_name = 'laion/CLIP-ViT-bigG-14-laion2B-39B-b160k'
    else:
        model_name = args.model
        
    with fabric.device:
        processor = transformers.AutoProcessor.from_pretrained(model_name)
        model = load_model(model_name, args.ckpt if args.ckpt else None)

    query_list = 'datasets/coco_test.json'
    
    with open(query_list) as f:
        query_list = json.loads(f.read())

    args.query_list = query_list

    query_dataset = QueryLoader(query_list, processor)
    query_loader = DataLoader(
        query_dataset, 
        num_workers=num_workers, 
        batch_size=micro_batch_size, 
        shuffle=False, 
        drop_last=False, 
        pin_memory=False,
        collate_fn=collate_fn
    )
    query_loader = fabric.setup_dataloaders(query_loader)

    model.eval().to(fabric.device)
    test(fabric, model, query_loader)

@torch.no_grad()
def test(fabric: L.Fabric, model: torch.nn.Module, query_loader) -> torch.Tensor:
    fabric.print("Testing ...")
    
    all_image_features = []
    all_text_features = []
    all_num_captions = []

    for samples in query_loader:
        image, text, num_captions = samples

        # 이미지 임베딩 계산
        image_features = model.get_image_features(pixel_values=image)
        image_features = F.normalize(image_features, dim=-1)
        
        # 텍스트 임베딩 계산
        text_features = model.get_text_features(input_ids=text)
        text_features = F.normalize(text_features, dim=-1)
        
        all_image_features.append(image_features)
        all_text_features.append(text_features)
        all_num_captions.extend(num_captions)

    # 모든 특성 벡터 연결
    images = torch.cat(all_image_features)
    texts = torch.cat(all_text_features)
    
    # 이미지-텍스트 유사도 계산
    similarity = torch.mm(images, texts.t())
    
    # 각 이미지에 대한 캡션 그룹 생성
    caption_ends = np.cumsum(all_num_captions)
    caption_starts = np.concatenate(([0], caption_ends[:-1]))
    
    # Image to Text (I2T) 평가
    i2t_ranks = []
    for i in range(len(images)):
        start_idx = caption_starts[i]
        end_idx = caption_ends[i]
        sims = similarity[i]
        target_sims = sims[start_idx:end_idx]
        max_target_sim = target_sims.max()
        rank = (sims > max_target_sim).sum()
        i2t_ranks.append(rank)
    
    i2t_ranks = torch.tensor(i2t_ranks)
    
    # Text to Image (T2I) 평가
    t2i_ranks = []
    for i, (start_idx, end_idx) in enumerate(zip(caption_starts, caption_ends)):
        for j in range(start_idx, end_idx):
            sims = similarity[:, j]
            rank = (sims > similarity[i, j]).sum()
            t2i_ranks.append(rank)
    
    t2i_ranks = torch.tensor(t2i_ranks)
    
    # Recall 계산
    recall_i2t_1 = (i2t_ranks < 1).float().mean().item() * 100
    recall_i2t_5 = (i2t_ranks < 5).float().mean().item() * 100
    recall_i2t_25 = (i2t_ranks < 25).float().mean().item() * 100
    recall_i2t_50 = (i2t_ranks < 50).float().mean().item() * 100
    
    recall_t2i_1 = (t2i_ranks < 1).float().mean().item() * 100
    recall_t2i_5 = (t2i_ranks < 5).float().mean().item() * 100
    recall_t2i_25 = (t2i_ranks < 25).float().mean().item() * 100
    recall_t2i_50 = (t2i_ranks < 50).float().mean().item() * 100
    
    fabric.print(f"Text-to-Image: {recall_t2i_1:.2f} & {recall_t2i_5:.2f} & {recall_t2i_25:.2f} & {recall_t2i_50:.2f}")
    fabric.print(f"Image-to-Text: {recall_i2t_1:.2f} & {recall_i2t_5:.2f} & {recall_i2t_25:.2f} & {recall_i2t_50:.2f}")

if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default='B')
    parser.add_argument("--ckpt", type=str, default=None)
    args = parser.parse_args()

    main(args)