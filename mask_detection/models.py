from django.db import models
from django.utils import timezone

class DetectionRecord(models.Model):
    SOURCE_CHOICES = [
        ('live_camera', 'Live Camera'),
        ('uploaded_image', 'Uploaded Image'),
        ('webcam_capture', 'Webcam Capture'),
    ]
    
    PREDICTION_CHOICES = [
        ('Mask', 'Mask'),
        ('No Mask', 'No Mask'),
    ]
    
    image_path = models.CharField(max_length=500, blank=True, null=True)
    prediction = models.CharField(max_length=10, choices=PREDICTION_CHOICES)
    confidence_score = models.FloatField()
    source = models.CharField(max_length=20, choices=SOURCE_CHOICES)
    timestamp = models.DateTimeField(default=timezone.now)
    
    # Add this field to store the actual image
    detected_image = models.ImageField(upload_to='detected_images/', blank=True, null=True)
    
    # Optional: Store the original uploaded image as well
    original_image = models.ImageField(upload_to='original_images/', blank=True, null=True)
    
    def __str__(self):
        return f"{self.prediction} - {self.confidence_score:.2f} - {self.timestamp}"
    
    class Meta:
        ordering = ['-timestamp']

    