import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.transforms import functional as F
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2
import time
import pickle
import os
from deepface import DeepFace

# COCO 데이터셋 클래스 이름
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


class RealtimeFaceRecognition:
    def __init__(self, confidence_threshold=0.5, face_db_path="face_database"):
        """
        실시간 얼굴 인식 클래스
        
        Args:
            confidence_threshold: 객체 검출 신뢰도
            face_db_path: 얼굴 데이터베이스 경로
        """
        self.confidence_threshold = confidence_threshold
        self.face_db_path = face_db_path
        
        # 디바이스 설정
        self.device = self._get_device()
        
        # Mask R-CNN 모델 로드
        print("📦 Mask R-CNN 모델 로딩 중...")
        self.model = self._load_model()
        
        # 얼굴 데이터베이스 로드
        self.face_db = self._load_face_db()
        
        # 한글 폰트 로드
        self.font = self._load_korean_font()
        
        # 성능 측정
        self.fps = 0
        self.frame_count = 0
        
    def _get_device(self):
        """GPU/CPU 자동 선택"""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"🚀 GPU 사용: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device("cpu")
            print("⚠️  CPU 모드")
        return device
    
    def _load_model(self):
        """Mask R-CNN 모델 로드"""
        try:
            from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights
            weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
            model = maskrcnn_resnet50_fpn(weights=weights)
        except:
            model = maskrcnn_resnet50_fpn(pretrained=True)
        
        model.to(self.device)
        model.eval()
        print("✅ 모델 로딩 완료!")
        return model
    
    def _load_face_db(self):
        """얼굴 데이터베이스 로드"""
        db_file = os.path.join(self.face_db_path, "face_db.pkl")
        if os.path.exists(db_file):
            with open(db_file, 'rb') as f:
                face_db = pickle.load(f)
            print(f"👥 등록된 얼굴: {', '.join(face_db.keys())}")
            return face_db
        else:
            print("⚠️  등록된 얼굴이 없습니다. detect_face.py로 먼저 등록하세요.")
            return {}
    
    def _load_korean_font(self):
        """한글 폰트 로드"""
        try:
            return cv2.FONT_HERSHEY_SIMPLEX
        except:
            return cv2.FONT_HERSHEY_SIMPLEX
    
    def detect_objects(self, frame):
        """프레임에서 객체 검출"""
        # OpenCV (BGR) → PIL (RGB)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        image_tensor = F.to_tensor(image_pil).to(self.device)
        
        with torch.no_grad():
            predictions = self.model([image_tensor])
        
        pred = predictions[0]
        
        # person 클래스만 필터링
        person_indices = pred['labels'] == 1
        high_conf = pred['scores'] > self.confidence_threshold
        valid_indices = person_indices & high_conf
        
        boxes = pred['boxes'][valid_indices].cpu().numpy()
        scores = pred['scores'][valid_indices].cpu().numpy()
        
        return boxes, scores
    
    def recognize_face_simple(self, frame, box):
        """간단한 얼굴 인식 (빠른 버전)"""
        if len(self.face_db) == 0:
            return "Unknown"
        
        x1, y1, x2, y2 = map(int, box)
        
        # 여백 추가
        h, w = frame.shape[:2]
        margin = 20
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(w, x2 + margin)
        y2 = min(h, y2 + margin)
        
        face_region = frame[y1:y2, x1:x2]
        
        try:
            # 임시 파일 저장
            temp_path = "temp_webcam_face.jpg"
            cv2.imwrite(temp_path, face_region)
            
            # DeepFace 인식
            embedding_obj = DeepFace.represent(
                img_path=temp_path,
                model_name='Facenet',
                enforce_detection=False
            )
            
            if len(embedding_obj) == 0:
                return "Unknown"
            
            embedding = embedding_obj[0]["embedding"]
            
            # 데이터베이스와 비교
            best_match = "Unknown"
            best_similarity = 0.0
            
            for name, known_embedding in self.face_db.items():
                similarity = self._cosine_similarity(known_embedding, embedding)
                if similarity > 0.4 and similarity > best_similarity:
                    best_similarity = similarity
                    best_match = name
            
            # 임시 파일 삭제
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            return best_match if best_similarity > 0 else "Unknown"
            
        except:
            return "Unknown"
    
    def _cosine_similarity(self, a, b):
        """코사인 유사도 계산"""
        a = np.array(a)
        b = np.array(b)
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    def draw_results(self, frame, boxes, scores, names):
        """결과를 프레임에 그리기 (한글 지원)"""
        # OpenCV (BGR) → PIL (RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(pil_image)
        
        # 한글 폰트 로드
        try:
            font = ImageFont.truetype("malgun.ttf", 20)
        except:
            try:
                font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 20)
            except:
                try:
                    font = ImageFont.truetype("gulim.ttc", 20)
                except:
                    font = ImageFont.load_default()
        
        for box, score, name in zip(boxes, scores, names):
            x1, y1, x2, y2 = map(int, box)
            
            # 바운딩 박스 색상
            color = (0, 255, 0) if name != "Unknown" else (255, 0, 0)
            
            # 바운딩 박스 그리기
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            
            # 텍스트
            text = f"{name}: {score:.2%}"
            
            # 텍스트 배경
            text_bbox = draw.textbbox((x1, y1 - 30), text, font=font)
            draw.rectangle(text_bbox, fill=color)
            
            # 텍스트 그리기
            draw.text((x1, y1 - 30), text, fill=(255, 255, 255), font=font)
        
        # PIL (RGB) → OpenCV (BGR)
        frame_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        return frame_bgr
    
    def run(self, camera_id=0, skip_frames=5, resolution=(640, 480)):
        """
        실시간 웹캠 실행
        
        Args:
            camera_id: 카메라 ID (기본 0)
            skip_frames: 몇 프레임마다 검출할지 (5 = 5프레임마다 1번)
            resolution: 해상도 (width, height)
        """
        print("\n" + "="*60)
        print("🎥 실시간 얼굴 인식 시작")
        print("="*60)
        print("💡 사용법:")
        print("   - 'q' 키: 종료")
        print("   - 's' 키: 스크린샷 저장")
        print("   - 'r' 키: 얼굴 DB 새로고침")
        print("="*60)
        
        # 웹캠 열기
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print("❌ 웹캠을 열 수 없습니다!")
            return
        
        # 해상도 설정
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        
        frame_count = 0
        start_time = time.time()
        
        # 캐시 (마지막 검출 결과 저장)
        last_boxes = []
        last_scores = []
        last_names = []
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ 프레임을 읽을 수 없습니다!")
                    break
                
                frame_count += 1
                
                # 프레임 스킵 (성능 최적화)
                if frame_count % skip_frames == 0:
                    try:
                        # 객체 검출
                        boxes, scores = self.detect_objects(frame)
                        
                        # 얼굴 인식
                        names = []
                        for box in boxes:
                            name = self.recognize_face_simple(frame, box)
                            names.append(name)
                        
                        # 캐시 업데이트
                        last_boxes = boxes
                        last_scores = scores
                        last_names = names
                        
                    except Exception as e:
                        print(f"⚠️  검출 중 오류: {str(e)}")
                
                # 결과 그리기 (캐시 사용)
                if len(last_boxes) > 0:
                    frame = self.draw_results(frame, last_boxes, last_scores, last_names)
                
                # FPS 계산
                elapsed_time = time.time() - start_time
                fps = frame_count / elapsed_time
                
                # FPS 표시
                cv2.putText(
                    frame, 
                    f"FPS: {fps:.1f}", 
                    (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1, 
                    (0, 255, 0), 
                    2
                )
                
                # 검출된 사람 수 표시
                cv2.putText(
                    frame, 
                    f"People: {len(last_boxes)}", 
                    (10, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1, 
                    (0, 255, 0), 
                    2
                )
                
                # 종료 안내 표시
                cv2.putText(
                    frame, 
                    "Press 'Q' to quit", 
                    (10, frame.shape[0] - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, 
                    (0, 255, 255), 
                    1
                )
                
                # 화면 표시
                cv2.imshow('Mask R-CNN Realtime Face Recognition', frame)
                
                # 키 입력 처리 (더 확실하게)
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q') or key == 27:  # q, Q, ESC
                    print("\n👋 종료합니다...")
                    break
                elif key == ord('s') or key == ord('S'):
                    filename = f"screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"📸 스크린샷 저장: {filename}")
                elif key == ord('r') or key == ord('R'):
                    print("🔄 얼굴 DB 새로고침...")
                    self.face_db = self._load_face_db()
                
                # 창이 닫혔는지 확인
                if cv2.getWindowProperty('Mask R-CNN Realtime Face Recognition', cv2.WND_PROP_VISIBLE) < 1:
                    print("\n👋 창이 닫혔습니다. 종료합니다...")
                    break
        
        except KeyboardInterrupt:
            print("\n\n⚠️  Ctrl+C 감지! 종료 중...")
        except Exception as e:
            print(f"\n❌ 오류 발생: {str(e)}")
        finally:
            print("🧹 정리 중...")
        
        # 정리
        cap.release()
        cv2.destroyAllWindows()
        
        print("\n" + "="*60)
        print(f"✅ 종료 완료!")
        print(f"   평균 FPS: {fps:.1f}")
        print(f"   처리한 프레임: {frame_count}")
        print("="*60)


# ==================== 메인 실행 ====================

if __name__ == "__main__":
    # ====================================================
    # 🔥 설정 (여기만 수정!)
    # ====================================================
    
    CAMERA_ID = 0               # 웹캠 번호 (0 = 기본 웹캠)
    SKIP_FRAMES = 5             # 5프레임마다 1번 검출 (숫자 낮추면 느려짐)
    CONFIDENCE = 0.5            # 검출 신뢰도
    RESOLUTION = (640, 480)     # 해상도 (낮추면 빨라짐)
    
    # ====================================================
    
    print("="*60)
    print("🎉 Mask R-CNN 실시간 얼굴 인식 시스템")
    print("="*60)
    
    # 얼굴 DB 확인
    if not os.path.exists("face_database/face_db.pkl"):
        print("\n⚠️  주의: 등록된 얼굴이 없습니다!")
        print("   먼저 detect_face.py로 얼굴을 등록하세요.")
        print("   그래도 사람 검출은 작동합니다.\n")
    
    # 실시간 인식 시작
    recognizer = RealtimeFaceRecognition(
        confidence_threshold=CONFIDENCE,
        face_db_path="face_database"
    )
    
    recognizer.run(
        camera_id=CAMERA_ID,
        skip_frames=SKIP_FRAMES,
        resolution=RESOLUTION
    )