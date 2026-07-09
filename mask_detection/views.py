import os
import cv2
import base64
import uuid
import numpy as np  # Make sure this is imported
from django.shortcuts import render
from django.http import HttpResponse, StreamingHttpResponse, JsonResponse
from django.views.decorators import gzip
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from django.conf import settings
from django.utils import timezone
from .models import DetectionRecord
from .mask_detector import MaskDetector
from datetime import datetime

# Initialize the mask detector
MODEL_PATH = os.path.join(settings.BASE_DIR, 'best_face_mask_model.h5')
mask_detector = MaskDetector(MODEL_PATH)

def home(request):
    return render(request, 'mask_detection/home.html')

def about(request):
    return render(request, 'mask_detection/about.html')

from django.shortcuts import render, redirect
from django.core.mail import send_mail
from django.contrib import messages
from django.conf import settings

def contact(request):
    if request.method == 'POST':
        name = request.POST.get('name')
        email = request.POST.get('email')
        message = request.POST.get('message')
        
        # Email subject aur body banayein
        subject = f"Contact Form Message from {name}"
        
        # Complete email body
        email_body = f"""
        Name: {name}
        Email: {email}
        
        Message:
        {message}
        
        ---
        This message was sent from your Face Mask Detection Website Contact Form.
        """
        
        try:
            send_mail(
                subject,
                email_body,
                settings.EMAIL_HOST_USER, 
                ['projecttest09python@gmail.com'],  
                fail_silently=False,
            )
            
            # Success message
            messages.success(request, 'Your message has been sent successfully! We will get back to you soon.')
            return redirect('contact')
            
        except Exception as e:
            messages.error(request, f'Sorry, unable to send your message. Error: {str(e)}')
            return redirect('contact')
    
    return render(request, 'mask_detection/contact.html')

def live_camera(request):
    return render(request, 'mask_detection/live_camera.html')

def take_picture(request):
    return render(request, 'mask_detection/take_picture.html')

import os
import cv2
import base64
import uuid
import numpy as np
from django.shortcuts import render
from django.http import HttpResponse, StreamingHttpResponse, JsonResponse
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from django.conf import settings
from django.core.files import File
from .models import DetectionRecord
from .mask_detector import MaskDetector
from datetime import datetime
from PIL import Image
import io

# Initialize the mask detector
MODEL_PATH = os.path.join(settings.BASE_DIR, 'best_face_mask_model.h5')
mask_detector = MaskDetector(MODEL_PATH)

def save_image_to_model(record, image_cv2, is_detected=True):
    """Helper function to save OpenCV image to model field"""
    try:
        # Convert OpenCV image to PIL
        image_rgb = cv2.cvtColor(image_cv2, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        
        # Save to bytes buffer
        buffer = io.BytesIO()
        pil_image.save(buffer, format='JPEG', quality=85)
        buffer.seek(0)
        
        # Create filename
        prefix = "detected" if is_detected else "original"
        filename = f"{prefix}_{record.id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        
        # Save to model field
        if is_detected:
            record.detected_image.save(filename, File(buffer), save=False)
        else:
            record.original_image.save(filename, File(buffer), save=False)
        
        return True
    except Exception as e:
        print(f"Error saving image: {e}")
        return False

def detect_uploaded_image(request):

    if request.method == 'POST' and request.FILES.get('image'):
        uploaded_image = request.FILES['image']
        
        print(f"\n=== Processing uploaded image: {uploaded_image.name} ===")
        
        # Generate unique filename
        file_extension = os.path.splitext(uploaded_image.name)[1]
        unique_filename = f"uploaded_{uuid.uuid4().hex}{file_extension}"
        file_path = os.path.join('uploads', unique_filename)
        
        # Save the file
        saved_path = default_storage.save(file_path, ContentFile(uploaded_image.read()))
        full_path = os.path.join(settings.MEDIA_ROOT, saved_path)
        
        # Read image with OpenCV
        img = cv2.imread(full_path)
        
        if img is None:
            return JsonResponse({'error': 'Invalid image file'}, status=400)
        
        # Store original image info
        original_img_copy = img.copy()
        
        # Detect mask
        processed_img, results = mask_detector.detect_and_draw(img)
        
        # Convert results to JSON-serializable format
        serializable_results = []
        for result in results:
            serializable_results.append({
                'bbox': [int(x) for x in result['bbox']],
                'label': result['label'],
                'confidence': float(result['confidence'])
            })
        
        # Encode processed image to base64 for display
        _, buffer = cv2.imencode('.jpg', processed_img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Store in database for each detected face
        detection_records = []
        for result in serializable_results:
            # Create record
            record = DetectionRecord.objects.create(
                image_path=saved_path,
                prediction=result['label'],
                confidence_score=result['confidence'],
                source='uploaded_image'
            )
            
            # Save detected image (with bounding boxes)
            save_image_to_model(record, processed_img, is_detected=True)
            
            # Save original image for first detection only (to save space)
            if len(detection_records) == 0:
                save_image_to_model(record, original_img_copy, is_detected=False)
            
            record.save()
            detection_records.append(record)
            print(f"Saved to DB: {result['label']} with confidence {result['confidence']}")
        
        return JsonResponse({
            'success': True,
            'image': img_base64,
            'results': serializable_results,
            'saved_path': saved_path,
            'record_count': len(detection_records)
        })
    
    return JsonResponse({'error': 'No image provided'}, status=400)

def detect_webcam_capture(request):

    if request.method == 'POST' and request.POST.get('image_data'):
        image_data = request.POST.get('image_data')
        if 'base64,' in image_data:
            image_data = image_data.split('base64,')[1]
        
        # Decode base64 to image
        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if img is None:
            return JsonResponse({'error': 'Invalid image data'}, status=400)
        
        # Store original image copy
        original_img_copy = img.copy()
        
        # Detect mask
        processed_img, results = mask_detector.detect_and_draw(img)
        
        # Convert results to JSON-serializable format
        serializable_results = []
        for result in results:
            serializable_results.append({
                'bbox': [int(x) for x in result['bbox']],
                'label': result['label'],
                'confidence': float(result['confidence'])
            })
        
        # Encode processed image to base64
        _, buffer = cv2.imencode('.jpg', processed_img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Store in database
        detection_records = []
        for result in serializable_results:
            record = DetectionRecord.objects.create(
                prediction=result['label'],
                confidence_score=result['confidence'],
                source='webcam_capture',
                image_path=None
            )
            
            # Save detected image
            save_image_to_model(record, processed_img, is_detected=True)
            
            # Save original image for first detection
            if len(detection_records) == 0:
                save_image_to_model(record, original_img_copy, is_detected=False)
            
            record.save()
            detection_records.append(record)
        
        return JsonResponse({
            'success': True,
            'image': img_base64,
            'results': serializable_results,
            'record_count': len(detection_records)
        })
    
    return JsonResponse({'error': 'No image data provided'}, status=400)

def video_feed(request):
    """
    Video streaming generator function with database storage
    """
    def generate_frames():
        camera = None
        try:
            # Try to open camera with different indices
            for camera_index in [0, 1, -1]:
                camera = cv2.VideoCapture(camera_index)
                if camera.isOpened():
                    print(f"Successfully opened camera with index {camera_index}")
                    break
            
            if not camera or not camera.isOpened():
                print("ERROR: Could not open any camera")
                # Return error frame
                error_img = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(error_img, "Camera Error: No camera detected", (50, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                _, buffer = cv2.imencode('.jpg', error_img)
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                return
            
            frame_count = 0
            save_every_n_frames = 30  # Save every 30th frame
            
            while True:
                success, frame = camera.read()
                if not success:
                    print("Failed to read frame from camera")
                    break
                
                # Process the frame
                processed_frame, results = mask_detector.detect_and_draw(frame)
                
                # Store detection results in database (not every frame to avoid overload)
                for result in results:
                    if frame_count % save_every_n_frames == 0:
                        try:
                            record = DetectionRecord.objects.create(
                                prediction=result['label'],
                                confidence_score=float(result['confidence']),
                                source='live_camera',
                                image_path=None
                            )
                            # Save detected image
                            save_image_to_model(record, processed_frame, is_detected=True)
                            record.save()
                        except Exception as e:
                            print(f"Error saving to database: {e}")
                
                frame_count += 1
                
                # Encode frame as JPEG
                try:
                    _, buffer = cv2.imencode('.jpg', processed_frame, 
                                           [cv2.IMWRITE_JPEG_QUALITY, 80])
                    frame_bytes = buffer.tobytes()
                    
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                except Exception as e:
                    print(f"Error encoding frame: {e}")
                    break
                    
        except Exception as e:
            print(f"Error in video_feed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if camera and camera.isOpened():
                camera.release()
                print("Camera released")
    
    response = StreamingHttpResponse(generate_frames(), 
                                     content_type='multipart/x-mixed-replace; boundary=frame')
    response['Cache-Control'] = 'no-cache'
    return response

def get_detection_stats(request):
    """
    Get detection statistics for admin view
    """
    total_detections = DetectionRecord.objects.count()
    mask_count = DetectionRecord.objects.filter(prediction='Mask').count()
    no_mask_count = DetectionRecord.objects.filter(prediction='No Mask').count()
    recent_detections = DetectionRecord.objects.all()[:10]
    
    stats = {
        'total': total_detections,
        'mask_count': mask_count,
        'no_mask_count': no_mask_count,
        'mask_percentage': float((mask_count / total_detections * 100)) if total_detections > 0 else 0,
        'recent': [
            {
                'prediction': d.prediction,
                'confidence': float(d.confidence_score),
                'source': d.source,
                'timestamp': d.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                'has_image': bool(d.detected_image)
            }
            for d in recent_detections
        ]
    }
    
    return JsonResponse(stats)
