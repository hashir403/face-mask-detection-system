from django.urls import path
from . import views
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('', views.home, name='home'),
    path('about/', views.about, name='about'),
    path('contact/', views.contact, name='contact'),
    path('live_camera/', views.live_camera, name='live_camera'),
    path('video_feed/', views.video_feed, name='video_feed'),
    path('take_picture/', views.take_picture, name='take_picture'),
    path('detect_uploaded_image/', views.detect_uploaded_image, name='detect_uploaded_image'),
    path('detect_webcam_capture/', views.detect_webcam_capture, name='detect_webcam_capture'),
    path('get_detection_stats/', views.get_detection_stats, name='get_detection_stats'),
]
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)