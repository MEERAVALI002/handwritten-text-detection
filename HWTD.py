import cv2
import pytesseract

# Optional: set path if needed
# pytesseract.pytesseract.tesseract_cmd = r'path_to_tesseract'

def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    return thresh

img = cv2.imread("handwritten_sample.jpg")

processed = preprocess(img)

text = pytesseract.image_to_string(processed, config="--psm 6")

print("Detected Text:\n")
print(text)

cv2.imshow("Processed Image", processed)
cv2.waitKey(0)
cv2.destroyAllWindows()