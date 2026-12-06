
import easyocr

reader = easyocr.Reader(["en"], gpu=False)


def recognize_plate(plate_image):
    # Detect text from a cropped plate image
    results = reader.readtext(plate_image)

    recognized_text = []

    for result in results:
        text = result[1]
        confidence = float(result[2])

        recognized_text.append({
            "text": text,
            "confidence": confidence
        })

    return recognized_text
