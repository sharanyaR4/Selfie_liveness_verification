import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import os

def create_comparison_image(selfie_path, reference_path, similarity_score, result, output_path=None):
    """
    Create side-by-side comparison image with similarity score
    
    Args:
        selfie_path: Path to selfie image
        reference_path: Path to reference image
        similarity_score: Similarity score between images
        result: 'PASS' or 'FAIL'
        output_path: Path to save output image
    
    Returns:
        numpy.ndarray: Comparison image
    """
    # Read images
    selfie = cv2.imread(selfie_path)
    reference = cv2.imread(reference_path)
    
    if selfie is None or reference is None:
        raise ValueError("Could not read one or both images")
    
    # Resize images to same height
    target_height = 400
    selfie_h, selfie_w = selfie.shape[:2]
    reference_h, reference_w = reference.shape[:2]
    
    selfie_scale = target_height / selfie_h
    reference_scale = target_height / reference_h
    
    selfie_resized = cv2.resize(selfie, (int(selfie_w * selfie_scale), target_height))
    reference_resized = cv2.resize(reference, (int(reference_w * reference_scale), target_height))
    
    # Create comparison canvas
    gap = 50
    canvas_width = selfie_resized.shape[1] + reference_resized.shape[1] + gap
    canvas_height = target_height + 150
    
    canvas = np.ones((canvas_height, canvas_width, 3), dtype=np.uint8) * 255
    
    # Place images
    canvas[100:100+target_height, 0:selfie_resized.shape[1]] = selfie_resized
    canvas[100:100+target_height, selfie_resized.shape[1]+gap:] = reference_resized
    
    # Add labels and scores
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Title
    cv2.putText(canvas, "Live Selfie", (20, 50), font, 1, (0, 0, 0), 2)
    cv2.putText(canvas, "Reference Photo", (selfie_resized.shape[1] + gap + 20, 50), 
                font, 1, (0, 0, 0), 2)
    
    # Similarity score
    score_text = f"Similarity: {similarity_score:.4f}"
    cv2.putText(canvas, score_text, (canvas_width // 2 - 150, canvas_height - 80), 
                font, 1.2, (0, 0, 255), 2)
    
    # Result
    result_color = (0, 255, 0) if result == "PASS" else (0, 0, 255)
    cv2.putText(canvas, f"Result: {result}", (canvas_width // 2 - 100, canvas_height - 30), 
                font, 1.5, result_color, 3)
    
    # Save if output path provided
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, canvas)
    
    return canvas

def plot_similarity_score(similarity_score, threshold, output_path=None):
    """
    Create visualization of similarity score vs threshold
    
    Args:
        similarity_score: Calculated similarity score
        threshold: Threshold for pass/fail
        output_path: Path to save plot
    
    Returns:
        matplotlib.figure.Figure: Plot figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create bar chart
    categories = ['Similarity Score', 'Threshold']
    values = [similarity_score, threshold]
    colors = ['#2ecc71' if similarity_score <= threshold else '#e74c3c', '#3498db']
    
    bars = ax.bar(categories, values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.4f}',
                ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    # Styling
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Face Matching Similarity Score', fontsize=16, fontweight='bold')
    ax.set_ylim(0, max(values) * 1.2)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add result text
    result = "PASS" if similarity_score <= threshold else "FAIL"
    result_color = 'green' if result == "PASS" else 'red'
    ax.text(0.5, 0.95, f'Result: {result}', 
            transform=ax.transAxes,
            fontsize=18, fontweight='bold',
            color=result_color,
            ha='center', va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    
    # Save if output path provided
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig

def draw_face_box(image, face_coords, label=None, color=(0, 255, 0)):
    """
    Draw bounding box around detected face
    
    Args:
        image: Input image
        face_coords: Face coordinates (x, y, w, h)
        label: Optional label text
        color: Box color (BGR)
    
    Returns:
        numpy.ndarray: Image with face box
    """
    img_copy = image.copy()
    x, y, w, h = face_coords
    
    # Draw rectangle
    cv2.rectangle(img_copy, (x, y), (x + w, y + h), color, 2)
    
    # Add label if provided
    if label:
        cv2.putText(img_copy, label, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    
    return img_copy

def create_liveness_report(frames_data, output_path=None):
    """
    Create visual report of liveness detection process
    
    Args:
        frames_data: List of frame analysis data
        output_path: Path to save report
    
    Returns:
        matplotlib.figure.Figure: Report figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Liveness Detection Report', fontsize=16, fontweight='bold')
    
    # Extract data
    frame_numbers = [d['frame_num'] for d in frames_data]
    quality_scores = [d['quality_score'] for d in frames_data]
    blink_detected = [d.get('blink_detected', False) for d in frames_data]
    
    # Plot 1: Quality scores over time
    axes[0, 0].plot(frame_numbers, quality_scores, marker='o', color='#3498db', linewidth=2)
    axes[0, 0].axhline(y=0.6, color='r', linestyle='--', label='Threshold')
    axes[0, 0].set_xlabel('Frame Number')
    axes[0, 0].set_ylabel('Quality Score')
    axes[0, 0].set_title('Frame Quality Over Time')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Plot 2: Blink detection
    blink_frames = [fn for fn, b in zip(frame_numbers, blink_detected) if b]
    axes[0, 1].scatter(frame_numbers, [0] * len(frame_numbers), c='lightgray', s=100, label='No Blink')
    if blink_frames:
        axes[0, 1].scatter(blink_frames, [0] * len(blink_frames), c='green', s=200, 
                          marker='*', label='Blink Detected')
    axes[0, 1].set_xlabel('Frame Number')
    axes[0, 1].set_title(f'Blink Detection (Total: {sum(blink_detected)} blinks)')
    axes[0, 1].set_yticks([])
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Quality distribution
    axes[1, 0].hist(quality_scores, bins=20, color='#2ecc71', alpha=0.7, edgecolor='black')
    axes[1, 0].axvline(x=0.6, color='r', linestyle='--', label='Threshold')
    axes[1, 0].set_xlabel('Quality Score')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Quality Score Distribution')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Summary statistics
    axes[1, 1].axis('off')
    summary_text = f"""
    Summary Statistics:
    
    Total Frames: {len(frames_data)}
    Avg Quality: {np.mean(quality_scores):.3f}
    Min Quality: {np.min(quality_scores):.3f}
    Max Quality: {np.max(quality_scores):.3f}
    
    Total Blinks: {sum(blink_detected)}
    Blink Rate: {sum(blink_detected)/len(frames_data)*100:.1f}%
    
    Pass Criteria:
    ✓ Min 2 blinks detected
    ✓ Quality threshold: 0.6
    """
    axes[1, 1].text(0.1, 0.5, summary_text, fontsize=12, family='monospace',
                   verticalalignment='center')
    
    plt.tight_layout()
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig