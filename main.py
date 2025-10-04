#!/usr/bin/env python3
"""
Main script for Selfie Liveness Verification System
"""

import os
import sys
import yaml
import json
import argparse
from datetime import datetime
import cv2

from src.liveness_detection import LivenessCapture
from src.face_matching import FaceMatcher
from src.utils.logger import setup_logger
from src.utils.visualization import (
    create_comparison_image, 
    plot_similarity_score,
    create_liveness_report
)

def load_config(config_path='config/config.yaml'):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def ensure_directories(config):
    """Ensure all required directories exist"""
    dirs = [
        config['paths']['models'],
        config['paths']['sample_inputs'] + '/live_selfies',
        config['paths']['sample_inputs'] + '/reference_photos',
        config['paths']['sample_outputs'] + '/processed_frames',
        config['paths']['sample_outputs'] + '/results'
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)

def run_liveness_capture(config, output_path, logger):
    """
    Run liveness detection and capture selfie
    
    Args:
        config: Configuration dictionary
        output_path: Path to save captured selfie
        logger: Logger instance
    
    Returns:
        dict: Capture results
    """
    logger.info("="*60)
    logger.info("STEP 1: LIVENESS DETECTION & SELFIE CAPTURE")
    logger.info("="*60)
    
    # Initialize capture
    capture = LivenessCapture(config)
    
    # Capture selfie
    logger.info("\nStarting camera... Please look at the camera and blink naturally.")
    logger.info("The system will capture for 5 seconds.")
    
    result = capture.capture_selfie(save_path=output_path)
    
    # Display results
    logger.info("\n" + "-"*60)
    logger.info("LIVENESS DETECTION RESULTS:")
    logger.info("-"*60)
    for message in result['messages']:
        logger.info(f"  {message}")
    logger.info(f"  Total frames captured: {result['frames_captured']}")
    logger.info(f"  Best frame quality: {result['best_frame_score']:.3f}")
    logger.info("-"*60)
    
    # Create liveness report if enabled
    if config['output']['save_processed_frames'] and result['frames_data']:
        report_path = os.path.join(
            config['paths']['sample_outputs'],
            'results',
            f"liveness_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        )
        create_liveness_report(result['frames_data'], output_path=report_path)
        logger.info(f"  Liveness report saved to: {report_path}")
    
    return result

def run_face_matching(config, selfie_path, reference_path, logger):
    """
    Run face matching between selfie and reference photo
    
    Args:
        config: Configuration dictionary
        selfie_path: Path to selfie image
        reference_path: Path to reference image
        logger: Logger instance
    
    Returns:
        dict: Matching results
    """
    logger.info("\n" + "="*60)
    logger.info("STEP 2: FACE MATCHING VERIFICATION")
    logger.info("="*60)
    
    # Initialize matcher
    matcher = FaceMatcher(
        model_name=config['face_matching']['model'],
        distance_metric=config['face_matching']['distance_metric'],
        threshold=config['face_matching']['similarity_threshold'],
        detector_backend=config['face_matching']['detector_backend']
    )
    
    # Verify faces
    logger.info(f"\nComparing:")
    logger.info(f"  Selfie: {selfie_path}")
    logger.info(f"  Reference: {reference_path}")
    
    result = matcher.verify_faces(selfie_path, reference_path)
    
    # Display results
    logger.info("\n" + "-"*60)
    logger.info("FACE MATCHING RESULTS:")
    logger.info("-"*60)
    logger.info(f"  Model: {result['model']}")
    logger.info(f"  Distance Metric: {result['metric']}")
    
    # Handle None similarity_score
    if result['similarity_score'] is not None:
        logger.info(f"  Similarity Score: {result['similarity_score']:.4f}")
        logger.info(f"  Threshold: {result['threshold']:.4f}")
        logger.info(f"  Confidence: {result['confidence']:.2%}")
    else:
        logger.info(f"  Similarity Score: N/A (Face detection failed)")
        logger.info(f"  Threshold: {result['threshold']:.4f}")
        logger.info(f"  Confidence: N/A")
    
    logger.info(f"  Verified: {result['verified']}")
    logger.info(f"  Result: {result['result']}")
    logger.info("-"*60)
    
    return result

def save_results(config, liveness_result, matching_result, selfie_path, reference_path, logger):
    """
    Save results to JSON and create visualizations
    
    Args:
        config: Configuration dictionary
        liveness_result: Liveness detection results
        matching_result: Face matching results
        selfie_path: Path to selfie
        reference_path: Path to reference
        logger: Logger instance
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(config['paths']['sample_outputs'], 'results')
    
    # Prepare final results (convert numpy types to Python native types)
    final_results = {
        'timestamp': timestamp,
        'overall_result': 'PASS' if (liveness_result['liveness_passed'] and matching_result['verified']) else 'FAIL',
        'liveness_detection': {
            'passed': bool(liveness_result['liveness_passed']),
            'blink_count': int(liveness_result['blink_count']) if isinstance(liveness_result['blink_count'], (int, float)) else liveness_result['blink_count'],
            'frames_captured': int(liveness_result['frames_captured']) if isinstance(liveness_result['frames_captured'], (int, float)) else liveness_result['frames_captured'],
            'best_frame_score': float(liveness_result['best_frame_score']) if isinstance(liveness_result['best_frame_score'], (int, float)) else liveness_result['best_frame_score']
        },
        'face_matching': {
            'verified': bool(matching_result['verified']),
            'similarity_score': float(matching_result['similarity_score']) if matching_result['similarity_score'] is not None else 'N/A',
            'threshold': float(matching_result['threshold']),
            'confidence': float(matching_result['confidence']) if matching_result['confidence'] is not None else 'N/A',
            'model': str(matching_result['model']),
            'distance_metric': str(matching_result['metric'])
        },
        'images': {
            'selfie': selfie_path,
            'reference': reference_path
        }
    }
    
    # Save JSON
    if config['output']['json_output']:
        json_path = os.path.join(output_dir, f'results_{timestamp}.json')
        with open(json_path, 'w') as f:
            json.dump(final_results, f, indent=4)
        logger.info(f"\n  Results saved to: {json_path}")
    
    # Create comparison image
    if config['output']['save_visualization'] and matching_result['similarity_score'] is not None:
        comparison_path = os.path.join(output_dir, f'comparison_{timestamp}.png')
        create_comparison_image(
            selfie_path,
            reference_path,
            matching_result['similarity_score'],
            matching_result['result'],
            output_path=comparison_path
        )
        logger.info(f"  Comparison image saved to: {comparison_path}")
        
        # Create similarity plot
        plot_path = os.path.join(output_dir, f'similarity_plot_{timestamp}.png')
        plot_similarity_score(
            matching_result['similarity_score'],
            matching_result['threshold'],
            output_path=plot_path
        )
        logger.info(f"  Similarity plot saved to: {plot_path}")
    
    return final_results

def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description='Selfie Liveness Verification System')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--mode', type=str, choices=['live', 'test'], default='live',
                       help='Mode: live (capture from camera) or test (use existing images)')
    parser.add_argument('--selfie', type=str, help='Path to selfie image (test mode only)')
    parser.add_argument('--reference', type=str, help='Path to reference image')
    parser.add_argument('--output-dir', type=str, help='Output directory (optional)')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logger
    logger = setup_logger(
        'MainApp',
        log_file=os.path.join(config['paths']['sample_outputs'], 
                             f"app_{datetime.now().strftime('%Y%m%d')}.log")
    )
    
    # Ensure directories exist
    ensure_directories(config)
    
    logger.info("="*60)
    logger.info("SELFIE LIVENESS VERIFICATION SYSTEM")
    logger.info("="*60)
    logger.info(f"Mode: {args.mode.upper()}")
    logger.info(f"Configuration loaded from: {args.config}")
    
    try:
        # Determine selfie path
        if args.mode == 'live':
            # Live capture mode
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            selfie_path = os.path.join(
                config['paths']['sample_inputs'],
                'live_selfies',
                f'selfie_{timestamp}.jpg'
            )
            
            liveness_result = run_liveness_capture(config, selfie_path, logger)
            
            if not liveness_result['success']:
                logger.error("\nLiveness capture failed! Exiting.")
                return
            
            if not liveness_result['liveness_passed']:
                logger.warning("\nLiveness check FAILED! The selfie may not be from a live person.")
                response = input("Continue with face matching anyway? (y/n): ")
                if response.lower() != 'y':
                    logger.info("Exiting.")
                    return
        
        else:
            # Test mode with existing images
            if not args.selfie:
                logger.error("Error: --selfie argument required in test mode")
                return
            
            selfie_path = args.selfie
            logger.info(f"\nTest mode: Using existing selfie from {selfie_path}")
            
            # Create mock liveness result
            liveness_result = {
                'success': True,
                'liveness_passed': True,
                'blink_count': 0,
                'frames_captured': 0,
                'best_frame_score': 1.0,
                'messages': ['Test mode: Liveness check bypassed']
            }
        
        # Get reference image path
        if not args.reference:
            logger.error("\nError: --reference argument required")
            logger.info("Please provide path to reference photo (e.g., PAN card photo)")
            return
        
        reference_path = args.reference
        
        # Verify files exist
        if not os.path.exists(selfie_path):
            logger.error(f"Error: Selfie not found at {selfie_path}")
            return
        
        if not os.path.exists(reference_path):
            logger.error(f"Error: Reference image not found at {reference_path}")
            return
        
        # Run face matching
        matching_result = run_face_matching(config, selfie_path, reference_path, logger)
        
        if matching_result['result'] == 'ERROR':
            logger.error("\nFace matching failed! Please check the images and try again.")
            return
        
        # Save results
        final_results = save_results(
            config,
            liveness_result,
            matching_result,
            selfie_path,
            reference_path,
            logger
        )
        
        # Final summary
        logger.info("\n" + "="*60)
        logger.info("FINAL VERIFICATION RESULT")
        logger.info("="*60)
        logger.info(f"  Overall Result: {final_results['overall_result']}")
        logger.info(f"  Liveness Passed: {final_results['liveness_detection']['passed']}")
        logger.info(f"  Face Match Verified: {final_results['face_matching']['verified']}")
        logger.info("="*60)
        
        if final_results['overall_result'] == 'PASS':
            logger.info("\n[PASS] VERIFICATION SUCCESSFUL!")
            logger.info("The selfie matches the reference photo and passed liveness check.")
        else:
            logger.info("\n[FAIL] VERIFICATION FAILED!")
            if not final_results['liveness_detection']['passed']:
                logger.info("Reason: Liveness check failed")
            if not final_results['face_matching']['verified']:
                logger.info("Reason: Face matching failed")
        
    except KeyboardInterrupt:
        logger.info("\n\nProcess interrupted by user.")
    except Exception as e:
        logger.error(f"\nError: {str(e)}", exc_info=True)
        raise

if __name__ == '__main__':
    main()