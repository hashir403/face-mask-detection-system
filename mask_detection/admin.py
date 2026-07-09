from django.contrib import admin
from django.utils.html import format_html
from .models import DetectionRecord

@admin.register(DetectionRecord)
class DetectionRecordAdmin(admin.ModelAdmin):
    list_display = ('preview_image', 'prediction', 'confidence_score', 'source', 'timestamp')
    list_filter = ('prediction', 'source', 'timestamp')
    search_fields = ('prediction',)
    readonly_fields = ('timestamp', 'show_detected_image', 'show_original_image')
    
    fieldsets = (
        ('Detection Results', {
            'fields': ('prediction', 'confidence_score', 'source')
        }),
        ('Images', {
            'fields': ('show_detected_image', 'show_original_image', 'detected_image', 'original_image')
        }),
        ('Metadata', {
            'fields': ('timestamp', 'image_path')
        }),
    )
    
    def preview_image(self, obj):
        """Show thumbnail in list view"""
        if obj.detected_image and obj.detected_image.name:
            return format_html('<img src="{}" width="50" height="50" style="border-radius: 5px;" />', 
                             obj.detected_image.url)
        return "No Image"
    preview_image.short_description = 'Preview'
    
    def show_detected_image(self, obj):
        """Show full image in detail view"""
        if obj.detected_image and obj.detected_image.name:
            return format_html('<img src="{}" width="300" style="border-radius: 10px;" />', 
                             obj.detected_image.url)
        return "No Image Available"
    show_detected_image.short_description = 'Detected Image'
    
    def show_original_image(self, obj):
        """Show original image in detail view"""
        if obj.original_image and obj.original_image.name:
            return format_html('<img src="{}" width="300" style="border-radius: 10px;" />', 
                             obj.original_image.url)
        return "No Image Available"
    show_original_image.short_description = 'Original Image'