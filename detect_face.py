import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.transforms import functional as F
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import time
import pickle
import os
from deepface import DeepFace
import cv2

# COCO 데이터셋 클래스 이름 (80개)
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# 클래스별 색상
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0),
]

# ==================== 얼굴 인식 관련 함수 (DeepFace) ====================

def register_face(image_path, name, save_dir="face_database"):
    """
    얼굴 등록 (한 번만 실행) - DeepFace 사용
    
    Args:
        image_path: 얼굴 사진 경로
        name: 등록할 이름
        save_dir: 데이터베이스 저장 폴더
    """
    print(f"\n👤 얼굴 등록 중: {name}")
    
    # 데이터베이스 폴더 생성
    os.makedirs(save_dir, exist_ok=True)
    
    try:
        # DeepFace로 얼굴 임베딩 추출
        embedding_obj = DeepFace.represent(
            img_path=image_path,
            model_name='Facenet',  # Facenet, VGG-Face, ArcFace 등 선택 가능
            enforce_detection=True
        )
        
        # 임베딩 추출 (리스트의 첫 번째 얼굴)
        embedding = embedding_obj[0]["embedding"]
        
        # 데이터베이스 로드 또는 생성
        db_path = os.path.join(save_dir, "face_db.pkl")
        if os.path.exists(db_path):
            with open(db_path, 'rb') as f:
                face_db = pickle.load(f)
        else:
            face_db = {}
        
        # 등록
        face_db[name] = embedding
        
        # 저장
        with open(db_path, 'wb') as f:
            pickle.dump(face_db, f)
        
        print(f"✅ {name} 등록 완료!")
        print(f"   데이터베이스: {db_path}")
        return True
        
    except Exception as e:
        print(f"⚠️  얼굴 등록 실패: {str(e)}")
        return False


def cosine_similarity(a, b):
    """코사인 유사도 계산"""
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def recognize_faces(image, boxes, labels, save_dir="face_database", threshold=0.4):
    """
    검출된 person들의 얼굴 자동 인식 - DeepFace 사용
    
    Args:
        image: PIL Image
        boxes: 검출된 바운딩 박스
        labels: 검출된 라벨
        save_dir: 얼굴 데이터베이스 폴더
        threshold: 유사도 임계값 (높을수록 엄격, 0.6 권장)
    
    Returns:
        dict {인덱스: "이름"}
    """
    db_path = os.path.join(save_dir, "face_db.pkl")
    
    # 데이터베이스 확인
    if not os.path.exists(db_path):
        print("⚠️  등록된 얼굴이 없습니다. register_face()로 먼저 등록하세요.")
        return {}
    
    # 데이터베이스 로드
    with open(db_path, 'rb') as f:
        face_db = pickle.load(f)
    
    print(f"\n🔍 얼굴 인식 중... (등록된 사람: {', '.join(face_db.keys())})")
    
    # PIL Image를 OpenCV 형식으로 변환
    image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    # person 인덱스와 이름 매칭
    recognized_names = {}
    person_idx = 0
    
    for i, (box, label) in enumerate(zip(boxes, labels)):
        # person 클래스만 처리
        if COCO_CLASSES[label.item()] != 'person':
            continue
        
        # 바운딩 박스 좌표
        x1, y1, x2, y2 = map(int, box.tolist())
        
        # 여백 추가 (얼굴 검출 성공률 향상)
        h, w = image_cv.shape[:2]
        margin = 20
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(w, x2 + margin)
        y2 = min(h, y2 + margin)
        
        # 얼굴 영역 추출
        face_region = image_cv[y1:y2, x1:x2]
        
        # 임시 파일로 저장 (DeepFace는 파일 경로 필요)
        temp_path = "temp_face.jpg"
        cv2.imwrite(temp_path, face_region)
        
        try:
            # DeepFace로 임베딩 추출
            embedding_obj = DeepFace.represent(
                img_path=temp_path,
                model_name='Facenet',
                enforce_detection=False  # 검출 실패해도 계속 진행
            )
            
            if len(embedding_obj) == 0:
                print(f"   Person {person_idx}: 얼굴 검출 실패")
                recognized_names[person_idx] = "Unknown"
                person_idx += 1
                continue
            
            embedding = embedding_obj[0]["embedding"]
            
            # 데이터베이스와 비교
            best_match_name = "Unknown"
            best_similarity = 0.0
            
            for name, known_embedding in face_db.items():
                similarity = cosine_similarity(known_embedding, embedding)
                if similarity > threshold and similarity > best_similarity:
                    best_similarity = similarity
                    best_match_name = name
            
            recognized_names[person_idx] = best_match_name
            confidence = best_similarity * 100
            print(f"   Person {person_idx}: {best_match_name} (신뢰도: {confidence:.1f}%)")
            
        except Exception as e:
            print(f"   Person {person_idx}: 인식 실패 - {str(e)}")
            recognized_names[person_idx] = "Unknown"
        
        finally:
            # 임시 파일 삭제
            if os.path.exists(temp_path):
                os.remove(temp_path)
            person_idx += 1
    
    return recognized_names


# ==================== Mask R-CNN 관련 함수 ====================

def get_device():
    """사용 가능한 최적의 디바이스 선택"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"🚀 GPU 사용: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA 버전: {torch.version.cuda}")
        print(f"   GPU 메모리: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
    else:
        device = torch.device("cpu")
        print("⚠️  CPU 모드 (CUDA를 찾을 수 없음)")
    return device


def load_model(device):
    """COCO 데이터셋으로 사전 학습된 Mask R-CNN 모델 로드"""
    print("\n Mask R-CNN 모델 로딩 중...")
    
    try:
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights
        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        model = maskrcnn_resnet50_fpn(weights=weights)
    except:
        model = maskrcnn_resnet50_fpn(pretrained=True)
    
    model.to(device)
    model.eval()
    print(" 모델 로딩 완료!")
    return model


def preprocess_image(image_path):
    """이미지를 모델 입력 형식으로 변환"""
    image = Image.open(image_path).convert("RGB")
    image_tensor = F.to_tensor(image)
    return image, image_tensor


def detect_objects(model, image_tensor, device, confidence_threshold=0.7, target_classes=None):
    """Mask R-CNN으로 객체 검출"""
    image_tensor = image_tensor.to(device)
    
    start_time = time.time()
    with torch.no_grad():
        predictions = model([image_tensor])
    inference_time = time.time() - start_time
    
    print(f"⏱️  추론 시간: {inference_time:.3f}초")
    
    pred = predictions[0]
    
    # 신뢰도가 임계값 이상인 것만 필터링
    high_conf = pred['scores'] > confidence_threshold
    
    # 특정 클래스만 검출
    if target_classes is not None:
        target_indices = torch.zeros_like(pred['labels'], dtype=torch.bool)
        for class_name in target_classes:
            if class_name in COCO_CLASSES:
                class_id = COCO_CLASSES.index(class_name)
                target_indices |= (pred['labels'] == class_id)
        valid_indices = high_conf & target_indices
    else:
        valid_indices = high_conf
    
    boxes = pred['boxes'][valid_indices].cpu()
    masks = pred['masks'][valid_indices].cpu()
    scores = pred['scores'][valid_indices].cpu()
    labels = pred['labels'][valid_indices].cpu()
    
    return boxes, masks, scores, labels


def visualize_results(image, boxes, masks, scores, labels, custom_names=None):
    """검출 결과를 이미지에 그리기"""
    if image.mode != 'RGBA':
        image = image.convert('RGBA')
    
    overlay = Image.new('RGBA', image.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    
    # 한글 폰트 로드
    try:
        # Windows 한글 폰트 (맑은 고딕)
        font = ImageFont.truetype("malgun.ttf", 20)
    except:
        try:
            # Windows 다른 한글 폰트
            font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 20)
        except:
            try:
                # 굴림체
                font = ImageFont.truetype("gulim.ttc", 20)
            except:
                # 폰트 로드 실패시 기본 폰트
                font = ImageFont.load_default()
                print("⚠️  한글 폰트를 찾을 수 없어 기본 폰트 사용 (한글 깨질 수 있음)")
    
    person_count = 0
    
    for i, (box, mask, score, label) in enumerate(zip(boxes, masks, scores, labels)):
        class_name = COCO_CLASSES[label.item()]
        if class_name == 'N/A':
            continue
        
        # 커스텀 이름 처리
        display_name = class_name
        if class_name == 'person' and custom_names is not None:
            if isinstance(custom_names, dict):
                display_name = custom_names.get(person_count, "Unknown")
            person_count += 1
        
        # 클래스별 색상
        color = COLORS[label.item() % len(COLORS)]
        
        # 바운딩 박스 그리기
        x1, y1, x2, y2 = box.tolist()
        draw.rectangle([x1, y1, x2, y2], outline=color + (255,), width=3)
        
        # 라벨 텍스트
        text = f"{display_name}: {score:.2%}"
        
        # 텍스트 배경
        text_bbox = draw.textbbox((x1, y1 - 30), text, font=font)
        draw.rectangle(text_bbox, fill=color + (200,))
        draw.text((x1, y1 - 30), text, fill=(255, 255, 255, 255), font=font)
        
        # 마스크 오버레이
        mask_np = mask[0].numpy()
        mask_np = (mask_np > 0.5).astype(np.uint8) * 255
        mask_img = Image.fromarray(mask_np).convert("L")
        mask_img = mask_img.resize(image.size, Image.BILINEAR)
        
        colored_mask = Image.new("RGBA", image.size, color + (80,))
        overlay.paste(colored_mask, mask=mask_img)
    
    result = Image.alpha_composite(image, overlay)
    return result.convert('RGB')


def run_mask_rcnn(image_path, output_path="output.jpg", confidence_threshold=0.5,
                  target_classes=['person'], auto_recognize=True):
    """
    Mask R-CNN + 자동 얼굴 인식 실행 (DeepFace)
    
    Args:
        image_path: 입력 이미지 경로
        output_path: 결과 저장 경로
        confidence_threshold: 검출 신뢰도 임계값
        target_classes: 검출할 클래스 리스트
        auto_recognize: 자동 얼굴 인식 사용 여부
    """
    print("="*60)
    print("🎯 Mask R-CNN + DeepFace 얼굴 인식 시작")
    print("="*60)
    
    # 디바이스 설정 및 모델 로드
    device = get_device()
    model = load_model(device)
    
    # 이미지 전처리
    print(f"\n📸 이미지 로딩: {image_path}")
    image, image_tensor = preprocess_image(image_path)
    print(f"   이미지 크기: {image.size}")
    
    # 객체 검출
    print("\n🔍 객체 검출 중...")
    boxes, masks, scores, labels = detect_objects(
        model, image_tensor, device, confidence_threshold, target_classes
    )
    
    print(f"\n✨ 검출 완료: {len(boxes)}개의 객체 발견!")
    
    if len(boxes) == 0:
        print("\n⚠️  검출된 객체가 없습니다.")
        return
    
    # 자동 얼굴 인식
    recognized_names = {}
    if auto_recognize and 'person' in target_classes:
        try:
            recognized_names = recognize_faces(image, boxes, labels)
        except Exception as e:
            print(f"⚠️  얼굴 인식 중 오류: {str(e)}")
            print("   일반 라벨로 표시합니다.")
    
    # 시각화
    print(f"\n🎨 결과 시각화 중...")
    result_image = visualize_results(image.copy(), boxes, masks, scores, labels, recognized_names)
    result_image.save(output_path, quality=95)
    print(f"✅ 결과 저장 완료: {output_path}")
    print("\n" + "="*60)


# ==================== 메인 실행 ====================

if __name__ == "__main__":
    print("="*60)
    print("🎉 Mask R-CNN + DeepFace 자동 얼굴 인식")
    print("="*60)
    
    # ====================================================
    # 🔥 설정 (여기만 수정!)
    # ====================================================
    
    # 등록할 얼굴들 (처음 한 번만 등록, 이미 등록되어 있으면 자동 스킵)
    FACES_TO_REGISTER = [
        ('my_face.jpg', '상진이'),     # ← (사진경로, 이름) 형식
        ('friend.jpg', '바부'),     # ← 추가하려면 주석 해제
        ('mom.jpg', '나애리'),
        ('dad.jpg', '게이'),
    ]
    
    # 분석할 이미지
    IMAGE_TO_ANALYZE = "all.jpg"          # ← 분석할 사진
    OUTPUT_IMAGE = "result.jpg"             # ← 결과 저장 경로
    
    # ====================================================
    # 자동 실행 (아래는 건드리지 마세요!)
    # ====================================================
    
    # 얼굴 등록 (이미 등록된 사람은 자동 스킵)
    db_path = os.path.join("face_database", "face_db.pkl")
    
    if os.path.exists(db_path):
        with open(db_path, 'rb') as f:
            existing_db = pickle.load(f)
        print(f"\n📂 기존 데이터베이스 발견: {len(existing_db)}명 등록됨")
        print(f"   등록된 사람: {', '.join(existing_db.keys())}")
    else:
        existing_db = {}
        print("\n📂 새 데이터베이스 생성")
    
    # 새로운 얼굴 등록
    new_registrations = 0
    for face_path, name in FACES_TO_REGISTER:
        if name in existing_db:
            print(f"\n⏭️  {name}: 이미 등록되어 있음 (스킵)")
        else:
            if os.path.exists(face_path):
                success = register_face(face_path, name)
                if success:
                    new_registrations += 1
            else:
                print(f"\n⚠️  {face_path} 파일을 찾을 수 없습니다!")
    
    if new_registrations > 0:
        print(f"\n✅ {new_registrations}명 신규 등록 완료!")
    
    # 분석할 이미지가 있는지 확인
    if not os.path.exists(IMAGE_TO_ANALYZE):
        print(f"\n⚠️  {IMAGE_TO_ANALYZE} 파일을 찾을 수 없습니다!")
        print("   IMAGE_TO_ANALYZE 경로를 확인하세요.")
    else:
        # 사진 분석 실행
        print("\n" + "="*60)
        run_mask_rcnn(
            image_path=IMAGE_TO_ANALYZE,
            output_path=OUTPUT_IMAGE,
            confidence_threshold=0.5,
            target_classes=['person'],
            auto_recognize=True
        )
    
    print("\n" + "="*60)
    print("💡 다음 실행부터는:")
    print("   - 새로운 사람 추가: FACES_TO_REGISTER에 추가")
    print("   - 다른 사진 분석: IMAGE_TO_ANALYZE만 변경")
    print("   - 이미 등록된 사람은 자동으로 스킵됩니다!")
    print("="*60)