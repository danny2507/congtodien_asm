"""Fixed image-only preprocessing baselines."""
import cv2


def enhance(frames, kind):
    result = []
    for frame in frames:
        if kind == 'CLAHE':
            lab = cv2.cvtColor(frame, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = cv2.createCLAHE(clipLimit=2., tileGridSize=(4, 2)).apply(lab[:, :, 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        elif kind == 'Unsharp':
            out = cv2.addWeighted(frame, 1.5, cv2.GaussianBlur(frame, (0, 0), 1.), -.5, 0)
        else:
            raise ValueError(kind)
        result.append(out)
    return result
