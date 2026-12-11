import cv2 

def annonate_image(image,recognized_plates):
    #Draw bounding boxes and the number plate on the image
    #we first create a copy to avoid changing the original image 
    annonated=image.copy()

    for plate in recognized_plates:
        x1,y1,x2,y2=plate["coordinates"]
        plate_number=plate["plate_number"]
        #draw the rectangle around the plate
        cv2.rectangle(
            annonated,(x1,y1),(x2,y2),(0,255,0),2
        )
        #prepare the text label
        label=plate_number if plate_number else "Unreadable"

        #write the number plate
        cv2.putText(annonated, label, (x1,max(y1-10,20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,255,0),
                    2
                    )

        return annonated