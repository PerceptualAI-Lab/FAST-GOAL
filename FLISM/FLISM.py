import requests
from io import BytesIO
from PIL import Image
import numpy as np
from transformers import pipeline, CLIPProcessor, CLIPModel, YolosImageProcessor, YolosForObjectDetection
import cv2
import torch
import json
import jsonlines
import os
import time
from tqdm import tqdm
import gc

# Object Detection 모델 로드 (YOLOS-Base - 가장 큰 Pure ViT 모델)
# YOLOS 모델 크기별 옵션:
# - hustvl/yolos-tiny (가장 빠름, 작은 크기)
# - hustvl/yolos-small (중간 성능)  
# - hustvl/yolos-base (가장 정확함, 큰 크기) ← 현재 선택
detection_processor = YolosImageProcessor.from_pretrained("hustvl/yolos-base")
detection_model = YolosForObjectDetection.from_pretrained("hustvl/yolos-base")
detection_model.to("cuda:2")

# CLIP 모델 로드 (large patch 14 336 버전으로 변경)
model_name = "openai/clip-vit-large-patch14-336"
clip_model = CLIPModel.from_pretrained(model_name)
clip_processor = CLIPProcessor.from_pretrained(model_name)
# CLIP 모델도 GPU로 이동
clip_model.to("cuda:2")

# 메모리 정리 함수 추가
def cleanup_memory():
    """GPU와 CPU 메모리 정리"""
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

# 이미지 리사이징 함수 추가
def resize_image_if_needed(image_path, max_size=(2048, 1536)):
    with Image.open(image_path) as img:
        if img.size[0] > 4000 or img.size[1] > 3000:
            img.thumbnail(max_size, Image.LANCZOS)
            return img.copy()
        return img.copy()

# Object Detection을 수행하는 함수
def detect_objects(image, confidence_threshold=0.3, top_k=5):
    """
    YOLOS (Pure ViT, No Text)를 사용해 객체를 검출하고 상위 k개의 박스를 반환
    """
    inputs = detection_processor(images=image, return_tensors="pt")
    inputs = {k: v.to("cuda:2") for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = detection_model(**inputs)
    
    # 결과 후처리
    target_sizes = torch.tensor([image.size[::-1]]).to("cuda:2")  # (height, width)
    results = detection_processor.post_process_object_detection(
        outputs, target_sizes=target_sizes, threshold=confidence_threshold
    )[0]
    
    # 신뢰도 순으로 정렬하고 상위 k개만 선택
    scores = results["scores"].cpu()
    boxes = results["boxes"].cpu()
    
    # 신뢰도 순으로 정렬
    sorted_indices = scores.argsort(descending=True)[:top_k]
    
    top_boxes = boxes[sorted_indices]
    top_scores = scores[sorted_indices]
    
    # GPU 텐서 명시적 삭제
    del inputs, outputs, target_sizes, results
    
    return top_boxes, top_scores

# 이미지를 4사분면 + 중앙으로 나누는 함수
def create_fallback_crops(image):
    """
    이미지를 4사분면 + 중앙으로 나눠서 5개 crop 생성
    """
    width, height = image.size
    half_w, half_h = width // 2, height // 2
    quarter_w, quarter_h = width // 4, height // 4
    
    crops = []
    crop_names = []
    
    # 4사분면
    # 1. 좌상단
    crop1 = image.crop((0, 0, half_w, half_h))
    crops.append(crop1)
    crop_names.append("quadrant_1")
    
    # 2. 우상단  
    crop2 = image.crop((half_w, 0, width, half_h))
    crops.append(crop2)
    crop_names.append("quadrant_2")
    
    # 3. 좌하단
    crop3 = image.crop((0, half_h, half_w, height))
    crops.append(crop3)
    crop_names.append("quadrant_3")
    
    # 4. 우하단
    crop4 = image.crop((half_w, half_h, width, height))
    crops.append(crop4)
    crop_names.append("quadrant_4")
    
    # 5. 중앙 (4등분과 같은 크기)
    center_x1 = quarter_w
    center_y1 = quarter_h
    center_x2 = quarter_w + half_w
    center_y2 = quarter_h + half_h
    crop5 = image.crop((center_x1, center_y1, center_x2, center_y2))
    crops.append(crop5)
    crop_names.append("center")
    
    return crops, crop_names

# 모든 텍스트의 CLIP 임베딩을 계산하는 함수
def get_all_text_embeddings(texts):
    """
    모든 텍스트의 CLIP 임베딩 계산 (GPU에서 처리)
    """
    try:
        text_inputs = clip_processor(text=texts, return_tensors="pt", padding=True)
        # 입력을 GPU로 이동
        text_inputs = {k: v.to("cuda:2") for k, v in text_inputs.items()}
        
        with torch.no_grad():
            text_embeddings = clip_model.get_text_features(**text_inputs)
            # CPU로 즉시 이동하여 GPU 메모리 절약
            text_embeddings_cpu = text_embeddings.cpu()
        
        # GPU 텐서 명시적 삭제
        del text_inputs, text_embeddings
        
        return text_embeddings_cpu
    except Exception as e:
        print(f"Error in text embedding computation: {str(e)}")
        return None

# crop된 이미지들의 CLIP 임베딩을 계산하는 함수
def get_cropped_images_embeddings(cropped_images):
    """
    crop된 이미지들을 각각 CLIP 이미지 인코더에 넣어 CLS 토큰 임베딩 계산 (GPU에서 처리)
    """
    try:
        image_embeddings = []
        
        for cropped_img in cropped_images:
            # 각 crop된 이미지를 CLIP으로 처리
            image_inputs = clip_processor(images=cropped_img, return_tensors="pt")
            # 입력을 GPU로 이동
            image_inputs = {k: v.to("cuda:2") for k, v in image_inputs.items()}
            
            with torch.no_grad():
                # CLIP 이미지 인코더로 임베딩 계산 (GPU)
                image_embedding = clip_model.get_image_features(**image_inputs)
                # CPU로 즉시 이동하여 GPU 메모리 절약
                image_embedding_cpu = image_embedding.cpu()
                image_embeddings.append(image_embedding_cpu)
            
            # GPU 텐서 명시적 삭제
            del image_inputs, image_embedding
        
        return image_embeddings
    
    except Exception as e:
        print(f"Error in cropped images embedding computation: {str(e)}")
        return None

# bbox 좌표 계산하는 함수
def get_bbox_coordinates(image, crop_name, detected_boxes=None, index=None):
    """
    crop된 이미지의 원본 이미지에서의 bbox 좌표 계산
    """
    width, height = image.size
    print(f"Debug get_bbox_coordinates: crop_name = '{crop_name}', image_size = {width}x{height}")
    
    if crop_name == "quadrant_1":  # 좌상단
        half_w, half_h = width // 2, height // 2
        result = {"x1": 0, "y1": 0, "x2": half_w, "y2": half_h, "width": half_w, "height": half_h}
        print(f"Debug: quadrant_1 bbox = {result}")
        return result
        
    elif crop_name == "quadrant_2":  # 우상단
        half_w, half_h = width // 2, height // 2
        result = {"x1": half_w, "y1": 0, "x2": width, "y2": half_h, "width": half_w, "height": half_h}
        print(f"Debug: quadrant_2 bbox = {result}")
        return result
        
    elif crop_name == "quadrant_3":  # 좌하단
        half_w, half_h = width // 2, height // 2
        result = {"x1": 0, "y1": half_h, "x2": half_w, "y2": height, "width": half_w, "height": half_h}
        print(f"Debug: quadrant_3 bbox = {result}")
        return result
        
    elif crop_name == "quadrant_4":  # 우하단
        half_w, half_h = width // 2, height // 2
        result = {"x1": half_w, "y1": half_h, "x2": width, "y2": height, "width": half_w, "height": half_h}
        print(f"Debug: quadrant_4 bbox = {result}")
        return result
    
    elif crop_name == "center":  # 중앙
        quarter_w, quarter_h = width // 4, height // 4
        half_w, half_h = width // 2, height // 2
        x1, y1 = quarter_w, quarter_h
        x2, y2 = quarter_w + half_w, quarter_h + half_h
        result = {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "width": half_w, "height": half_h}
        print(f"Debug: center bbox = {result}")
        return result
    
    elif crop_name.startswith("det_") and detected_boxes is not None and index is not None:
        # detection된 객체의 bbox
        if index < len(detected_boxes):
            x1, y1, x2, y2 = detected_boxes[index].tolist()
            result = {
                "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
                "width": int(x2 - x1), "height": int(y2 - y1)
            }
            print(f"Debug: detection bbox = {result}")
            return result
    
    print(f"Debug: No matching condition for crop_name = '{crop_name}'")
    return None

def tokenize_caption(text):
    return [s.strip() for s in text.split('.') if s.strip()]

# 처리된 이미지 파일명들을 all_matched_results_detailed.json에서 추출하는 함수
def get_processed_image_files(final_json_path):
    """
    이미 처리된 이미지 파일명들을 all_matched_results_detailed.json에서 추출
    """
    if not os.path.exists(final_json_path):
        return set()
    
    try:
        with open(final_json_path, 'r') as f:
            all_results = json.load(f)
        
        processed_files = set()
        for result in all_results:
            if 'original_filename' in result:
                # 파일 경로에서 파일명만 추출
                filename = os.path.basename(result['original_filename'])
                processed_files.add(filename)
        
        return processed_files
    except Exception as e:
        print(f"기존 결과 파일 읽기 중 오류: {str(e)}")
        return set()

# 배치 저장 함수
def save_batch_results(all_results, batch_results, final_json_path):
    """
    배치 결과를 all_results에 추가하고 JSON 파일에 저장
    """
    all_results.extend(batch_results)
    
    try:
        with open(final_json_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"배치 저장 완료: 총 {len(all_results)}개 이미지 결과 저장됨")
        return True
    except Exception as e:
        print(f"배치 저장 중 오류: {str(e)}")
        return False

# 기본 경로 설정
base_path = ""
images_path = os.path.join(base_path, "./SA_1B")
annotations_path = os.path.join(base_path, "./SA_1B_captions_no_reasoning_refine.jsonl")

# 결과를 저장할 상위 디렉토리 설정
output_base_dir = "Long_Caption_SA_100k_FLISM_time_test"
os.makedirs(output_base_dir, exist_ok=True)

# JSON 파일 로드
annotations = []
with jsonlines.open(annotations_path, 'r') as reader:
    for obj in reader:
        if obj['image_file'].startswith('sa_'):
            annotations.append(obj)

# 전체 결과를 저장할 리스트
all_results = []

# 전체 JSON 파일 경로
final_json_path = os.path.join(output_base_dir, 'all_matched_results_detailed.json')

# 기존 JSON 파일이 있다면 로드하고 처리된 파일들 확인
processed_files = get_processed_image_files(final_json_path)

if os.path.exists(final_json_path):
    try:
        with open(final_json_path, 'r') as f:
            all_results = json.load(f)
        print(f"기존 결과 파일을 로드했습니다. 현재 {len(all_results)}개 결과가 있습니다.")
        print(f"이미 처리된 이미지 파일 수: {len(processed_files)}개")
    except:
        all_results = []
        print("기존 결과 파일 로드에 실패했습니다. 새로 시작합니다.")

# 처리되지 않은 이미지들만 필터링
unprocessed_annotations = []
for annotation in annotations:
    image_filename = annotation['image_file']
    if image_filename not in processed_files:
        unprocessed_annotations.append(annotation)

print(f"전체 이미지 수: {len(annotations)}개")
print(f"처리되지 않은 이미지 수: {len(unprocessed_annotations)}개")

if len(unprocessed_annotations) == 0:
    print("모든 이미지가 이미 처리되었습니다!")
    exit()

# 전체 처리 시작 시간 기록 (배치 처리 설정 후에 추가)
overall_start_time = time.time()
print(f"전체 처리 시작 시간: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(overall_start_time))}")

# 배치 처리 설정
BATCH_SIZE = 1000  # 1000개씩 배치 저장
batch_results = []  # 현재 배치 결과
processed_in_current_batch = 0

# 시간 누적 변수들 추가
total_load_time = 0
total_detection_time = 0
total_segment_time = 0
total_tokenize_time = 0
total_text_emb_time = 0
total_cropped_emb_time = 0
total_similarity_time = 0
total_save_time = 0
processed_count = 0

# 각 이미지에 대해 처리
for idx, annotation in enumerate(tqdm(unprocessed_annotations, desc="Processing images")):
    total_start_time = time.time()
    
    image_filename = annotation['image_file']
    image_path = os.path.join(images_path, image_filename)
    
    original_caption = annotation['description']  # 원본 캡션을 별도 변수로 저장

    # 이미지 로드 및 객체 검출
    try:
        # 1. 이미지 로드 및 리사이즈 시간 측정
        load_start = time.time()
        image = resize_image_if_needed(image_path)
        load_time = time.time() - load_start
        
        # 2. Object Detection 실행 시간 측정
        detection_start = time.time()
        detected_boxes, detected_scores = detect_objects(image, confidence_threshold=0.3, top_k=5)
        detection_time = time.time() - detection_start
        
    except Exception as e:
        print(f"Error processing {image_filename}: {str(e)}")
        continue  # 다음 이미지로 넘어감

    # 3. 모든 이미지 생성 시간 측정 (5개 영역 + 검출 객체)
    segment_start = time.time()
    
    segmented_image_paths = []  # 모든 이미지 경로들 저장
    cropped_images = []  # crop된 이미지들 저장

    # 항상 4사분면 + 중앙 crop을 먼저 추가
    fallback_crops, fallback_names = create_fallback_crops(image)
    for i, (crop_img, crop_name) in enumerate(zip(fallback_crops, fallback_names)):
        segmented_image_paths.append(f"{image_filename.split('.')[0]}_{crop_name}.png")
        cropped_images.append(crop_img)

    # detection된 객체가 있는 경우 추가로 포함
    if len(detected_boxes) > 0:
        for i, (box, score) in enumerate(zip(detected_boxes, detected_scores)):
            x1, y1, x2, y2 = box.tolist()
            
            # 박스 영역을 크롭
            cropped_image = np.array(image)[int(y1):int(y2), int(x1):int(x2)]
            
            if cropped_image.size > 0:  # 유효한 크롭 영역인지 확인
                cropped_img = Image.fromarray(np.uint8(cropped_image))
                
                segmented_image_paths.append(f"{image_filename.split('.')[0]}_det_{i+1}.png")
                cropped_images.append(cropped_img)
    
    segment_time = time.time() - segment_start

    # 4. 캡션 토큰화 시간 측정
    tokenize_start = time.time()
    tokenized_captions = tokenize_caption(original_caption)  # 원본 캡션 사용
    tokenize_time = time.time() - tokenize_start

    # 5. 모든 텍스트 CLIP 임베딩 계산 시간 측정
    all_text_emb_start = time.time()
    all_text_embeddings = get_all_text_embeddings(tokenized_captions)
    all_text_emb_time = time.time() - all_text_emb_start
    
    if all_text_embeddings is None:
        print(f"Skipping image {image_filename} due to text embedding computation error")
        continue

    # 6. 모든 이미지들의 CLIP 임베딩 계산 시간 측정
    cropped_emb_start = time.time()
    cropped_image_embeddings = get_cropped_images_embeddings(cropped_images)
    cropped_emb_time = time.time() - cropped_emb_start
    
    if cropped_image_embeddings is None:
        print(f"Skipping image {image_filename} due to cropped images embedding computation error")
        continue
    
    # 7. 유사도 계산 시간 측정 (모든 이미지들과 모든 텍스트들 - CPU에서 처리)
    similarity_start = time.time()
    similarity_matrix = []
    
    # 모든 임베딩이 CPU에 있으므로 CPU에서 유사도 계산
    for img_emb in cropped_image_embeddings:
        similarities = []
        for text_emb in all_text_embeddings:
            # 코사인 유사도 계산 (CPU)
            similarity = torch.cosine_similarity(img_emb, text_emb, dim=-1)
            similarities.append(similarity.item())
        similarity_matrix.append(similarities)
    
    similarity_matrix = np.array(similarity_matrix)
    similarity_time = time.time() - similarity_start

    # 8. 매칭 및 저장 시간 측정
    save_start = time.time()
    
    # 새로운 형식으로 결과 준비 (배치에 추가할 데이터)
    new_format_data = {
        "original_caption": original_caption,  # 원본 전체 캡션 사용
        "original_filename": image_path,
        "segment": []
    }
    
    for j, token_caption in enumerate(tokenized_captions):
        if len(cropped_image_embeddings) > 0:
            i = np.argmax(similarity_matrix[:, j])
            similarity_score = float(similarity_matrix[i, j])
            matched_image_path = segmented_image_paths[i]
            
            # bbox 좌표 계산 - crop_name 추출 방식 개선
            filename = segmented_image_paths[i]
            print(f"Debug: filename = {filename}")  # 디버그용
            
            # detection 객체인지 확인
            if '_det_' in filename:
                det_index = int(filename.split('_det_')[1].replace('.png', '')) - 1
                bbox_coords = get_bbox_coordinates(image, f"det_{det_index+1}", detected_boxes, det_index)
                print(f"Debug: detection object, det_index = {det_index}")  # 디버그용
            else:
                # quadrant나 center 추출
                if 'quadrant_1' in filename:
                    crop_name = "quadrant_1"
                elif 'quadrant_2' in filename:
                    crop_name = "quadrant_2"
                elif 'quadrant_3' in filename:
                    crop_name = "quadrant_3"
                elif 'quadrant_4' in filename:
                    crop_name = "quadrant_4"
                elif 'center' in filename:
                    crop_name = "center"
                else:
                    crop_name = "unknown"
                    print(f"Debug: Unknown filename pattern: {filename}")
                
                print(f"Debug: extracted crop_name = '{crop_name}'")  # 디버그용
                bbox_coords = get_bbox_coordinates(image, crop_name)
            
            segment_info = {
                "caption": token_caption,
                "filename": matched_image_path,
                "similarity_score": similarity_score
            }
            
            if bbox_coords:
                segment_info["bbox_coordinates"] = bbox_coords
                print(f"Debug: bbox_coords = {bbox_coords}")  # 디버그용
            else:
                print(f"Debug: bbox_coords is None for {crop_name}")  # 디버그용
            
            new_format_data["segment"].append(segment_info)
    
    # 배치 결과 리스트에 추가
    batch_results.append(new_format_data)
    processed_in_current_batch += 1
    
    save_time = time.time() - save_start
    total_time = time.time() - total_start_time
    
    # 시간 측정 결과 출력
    print(f"\n=== {image_filename} 처리 시간 분석 ===")
    print(f"1. 이미지 로드/리사이즈: {load_time:.3f}초")
    print(f"2. Object Detection (YOLOS-Base): {detection_time:.3f}초 (검출 객체: {len(detected_boxes)}개)")
    print(f"3. 모든 이미지 생성: {segment_time:.3f}초")
    print(f"   -> 4사분면 + 중앙: 5개 (항상 포함)")
    print(f"   -> Detection 객체: {len(detected_boxes)}개")
    print(f"   -> 총 이미지: {len(cropped_images)}개")
    print(f"4. 캡션 토큰화: {tokenize_time:.3f}초 (문장 개수: {len(tokenized_captions)}개)")
    print(f"5. 모든 텍스트 CLIP 임베딩: {all_text_emb_time:.3f}초")
    print(f"6. 모든 이미지 CLIP 임베딩: {cropped_emb_time:.3f}초")
    print(f"7. 유사도 계산: {similarity_time:.3f}초")
    print(f"8. 매칭 및 저장: {save_time:.3f}초")
    print(f"전체 처리 시간: {total_time:.3f}초")
    print(f"현재 배치 진행률: {processed_in_current_batch}/{BATCH_SIZE}")
    print("=" * 50)

    # 각 단계별 시간을 누적 변수에 추가
    total_load_time += load_time
    total_detection_time += detection_time
    total_segment_time += segment_time
    total_tokenize_time += tokenize_time
    total_text_emb_time += all_text_emb_time
    total_cropped_emb_time += cropped_emb_time
    total_similarity_time += similarity_time
    total_save_time += save_time
    processed_count += 1
    
    # 배치 크기에 도달하면 저장
    if processed_in_current_batch >= BATCH_SIZE:
        print(f"\n=== 배치 저장 중 ({BATCH_SIZE}개 이미지) ===")
        if save_batch_results(all_results, batch_results, final_json_path):
            # 배치 초기화
            batch_results = []
            processed_in_current_batch = 0
            print(f"배치 저장 완료! 총 {len(all_results)}개 이미지 저장됨")
        else:
            print("배치 저장 실패!")
    
    # 메모리 정리 - 10개 이미지마다 또는 긴 처리 시간 후
    if (idx + 1) % 10 == 0 or total_time > 30:
        print(f"메모리 정리 중... (이미지 {idx + 1}개 처리 완료)")
        # 변수들 명시적 삭제
        del cropped_images, cropped_image_embeddings, all_text_embeddings
        del similarity_matrix, new_format_data
        del detected_boxes, detected_scores
        if 'image' in locals():
            del image
        if 'fallback_crops' in locals():
            del fallback_crops
        
        # 메모리 정리 실행
        cleanup_memory()
        print("메모리 정리 완료!")

# 마지막 배치 저장 (1000개 미만인 경우)
if len(batch_results) > 0:
    print(f"\n=== 마지막 배치 저장 중 ({len(batch_results)}개 이미지) ===")
    if save_batch_results(all_results, batch_results, final_json_path):
        print(f"마지막 배치 저장 완료! 총 {len(all_results)}개 이미지 저장됨")
    else:
        print("마지막 배치 저장 실패!")

# 전체 처리 완료 시간 계산
overall_end_time = time.time()
total_processing_time = overall_end_time - overall_start_time

# 시간 통계를 딕셔너리로 구성
time_statistics = {
    "processing_info": {
        "start_time": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(overall_start_time)),
        "end_time": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(overall_end_time)),
        "total_processing_time_seconds": round(total_processing_time, 3),
        "total_processing_time_minutes": round(total_processing_time/60, 2),
        "total_processing_time_hours": round(total_processing_time/3600, 2)
    },
    "image_counts": {
        "total_annotations": len(annotations),
        "unprocessed_annotations": len(unprocessed_annotations),
        "processed_images": processed_count,
        "final_results_count": len(all_results)
    },
    "cumulative_times_seconds": {
        "total_processing": round(total_processing_time, 3),
        "image_load": round(total_load_time, 3),
        "object_detection": round(total_detection_time, 3),
        "image_generation": round(total_segment_time, 3),
        "caption_tokenize": round(total_tokenize_time, 3),
        "text_clip_embedding": round(total_text_emb_time, 3),
        "image_clip_embedding": round(total_cropped_emb_time, 3),
        "similarity_calculation": round(total_similarity_time, 3),
        "matching_and_saving": round(total_save_time, 3)
    },
    "average_times_per_image_seconds": {},
    "time_percentages": {}
}

# 평균 시간 계산 (처리된 이미지가 있는 경우에만)
if processed_count > 0:
    time_statistics["average_times_per_image_seconds"] = {
        "total_per_image": round(total_processing_time/processed_count, 3),
        "image_load": round(total_load_time/processed_count, 3),
        "object_detection": round(total_detection_time/processed_count, 3),
        "image_generation": round(total_segment_time/processed_count, 3),
        "caption_tokenize": round(total_tokenize_time/processed_count, 3),
        "text_clip_embedding": round(total_text_emb_time/processed_count, 3),
        "image_clip_embedding": round(total_cropped_emb_time/processed_count, 3),
        "similarity_calculation": round(total_similarity_time/processed_count, 3),
        "matching_and_saving": round(total_save_time/processed_count, 3)
    }
    
    # 각 단계별 시간 비율 계산
    time_statistics["time_percentages"] = {
        "image_load": round(total_load_time/total_processing_time*100, 1),
        "object_detection": round(total_detection_time/total_processing_time*100, 1),
        "image_generation": round(total_segment_time/total_processing_time*100, 1),
        "caption_tokenize": round(total_tokenize_time/total_processing_time*100, 1),
        "text_clip_embedding": round(total_text_emb_time/total_processing_time*100, 1),
        "image_clip_embedding": round(total_cropped_emb_time/total_processing_time*100, 1),
        "similarity_calculation": round(total_similarity_time/total_processing_time*100, 1),
        "matching_and_saving": round(total_save_time/total_processing_time*100, 1)
    }

# 시간 통계를 JSON 파일로 저장
time_log_path = os.path.join(output_base_dir, "processing_time_statistics.json")
try:
    with open(time_log_path, 'w') as f:
        json.dump(time_statistics, f, indent=2, ensure_ascii=False)
    print(f"시간 통계 JSON 파일 저장 완료: {time_log_path}")
except Exception as e:
    print(f"시간 통계 JSON 파일 저장 중 오류: {str(e)}")


print("\n" + "="*70)
print("전체 처리 완료!")
print("="*70)
print(f"전체 처리 소요 시간: {total_processing_time:.3f}초 ({total_processing_time/60:.2f}분 / {total_processing_time/3600:.2f}시간)")
print(f"처리 시작 시간: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(overall_start_time))}")
print(f"처리 완료 시간: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(overall_end_time))}")
print(f"총 처리된 이미지 수: {processed_count}개")

if processed_count > 0:
    print(f"\n=== 평균 처리 시간 통계 ===")
    print(f"이미지당 평균 전체 처리 시간: {total_processing_time/processed_count:.3f}초")
    print(f"평균 이미지 로드/리사이즈: {total_load_time/processed_count:.3f}초")
    print(f"평균 Object Detection: {total_detection_time/processed_count:.3f}초")
    print(f"평균 이미지 생성: {total_segment_time/processed_count:.3f}초")
    print(f"평균 캡션 토큰화: {total_tokenize_time/processed_count:.3f}초")
    print(f"평균 텍스트 CLIP 임베딩: {total_text_emb_time/processed_count:.3f}초")
    print(f"평균 이미지 CLIP 임베딩: {total_cropped_emb_time/processed_count:.3f}초")
    print(f"평균 유사도 계산: {total_similarity_time/processed_count:.3f}초")
    print(f"평균 매칭 및 저장: {total_save_time/processed_count:.3f}초")
    
    print(f"\n=== 전체 누적 시간 ===")
    print(f"- 전체 처리 시간: {total_processing_time:.3f}초 ({total_processing_time/60:.2f}분)")
    print(f"- 이미지 로드/리사이즈: {total_load_time:.3f}초 ({total_load_time/total_processing_time*100:.1f}%)")
    print(f"- Object Detection: {total_detection_time:.3f}초 ({total_detection_time/total_processing_time*100:.1f}%)")
    print(f"- 이미지 생성: {total_segment_time:.3f}초 ({total_segment_time/total_processing_time*100:.1f}%)")
    print(f"- 캡션 토큰화: {total_tokenize_time:.3f}초 ({total_tokenize_time/total_processing_time*100:.1f}%)")
    print(f"- 텍스트 CLIP 임베딩: {total_text_emb_time:.3f}초 ({total_text_emb_time/total_processing_time*100:.1f}%)")
    print(f"- 이미지 CLIP 임베딩: {total_cropped_emb_time:.3f}초 ({total_cropped_emb_time/total_processing_time*100:.1f}%)")
    print(f"- 유사도 계산: {total_similarity_time:.3f}초 ({total_similarity_time/total_processing_time*100:.1f}%)")
    print(f"- 매칭 및 저장: {total_save_time:.3f}초 ({total_save_time/total_processing_time*100:.1f}%)")

print("모든 train set 이미지 처리가 완료되었습니다.")
print(f"최종 결과 파일: {final_json_path}")
print(f"총 처리된 이미지 수: {len(all_results)}개")

# 최종 메모리 정리
cleanup_memory()
print("GPU 메모리 정리 완료")