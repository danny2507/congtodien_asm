"""History rejection and image fallback policy with fixed thresholds."""

def history_rejected(row,threshold=.01):
    return float(row['effective_history_weight'])<threshold


def decision(row,image,threshold=.01,confidence_threshold=.95):
    reject=history_rejected(row,threshold)
    pred=image['prediction'] if reject else row['prediction']
    confidence=float(image['confidence'] if reject else row['confidence'])
    return {'history_abstained':reject,'prediction':pred,'confidence':confidence,
            'reading_status':'candidate' if confidence>=confidence_threshold else 'review_or_recapture'}
