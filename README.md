# Automated-OMR-Evaluation-Scoring-System
Automated OMR (Optical Mark Recognition) grading system using Python and OpenCV. Detects filled bubbles, extracts Student IDs, grades answers against an answer key, and generates a CSV report and a visual PDF highlighting correct and incorrect selections. Ready-to-use solution for fast, accurate, and professional OMR evaluation.
# code
# ======================
# 1️⃣ IMPORT LIBRARIES
# ======================
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import os
import shutil

# ======================
# 2️⃣ LOAD IMAGES FROM GOOGLE DRIVE
# ======================
from google.colab import drive
drive.mount('/content/drive')

# Change path to your OMR images folder
image_dir = "/content/drive/MyDrive/Colab Notebooks/OMRImages"
image_files = [os.path.join(image_dir,f) for f in os.listdir(image_dir)
               if f.lower().endswith(('.jpg','.jpeg','.png'))]

print(f"✅ Found {len(image_files)} images")
images = [cv2.imread(f) for f in image_files]

# ======================
# 3️⃣ DEFINE ANSWER KEY & OPTIONS
# ======================
answer_key = {1:'B',2:'D',3:'A',4:'C',5:'B'}  # update per sheet
options_per_question = 4
option_map = {0:'A',1:'B',2:'C',3:'D'}

# ======================
# 4️⃣ DEFINE STUDENT ID AREA (top-left)
# ======================
student_id_area = (10, 60, 10, 300)  # adjust per sheet (y1,y2,x1,x2)
digit_width = 30
digit_height = 40

# ======================
# 5️⃣ PREPROCESS IMAGES
# ======================
processed_images = []
for img in images:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray,(5,5),0)
    thresh = cv2.adaptiveThreshold(blur,255,cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV,11,2)
    processed_images.append(thresh)

# ======================
# 6️⃣ DETECT BUBBLES
# ======================
def get_sorted_bubbles(thresh_img):
    cnts,_ = cv2.findContours(thresh_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bubble_cnts = []
    for c in cnts:
        x,y,w,h = cv2.boundingRect(c)
        aspect_ratio = w/float(h)
        if 0.5<=aspect_ratio<=1.5 and 10<w<60 and 10<h<60:
            bubble_cnts.append((x,y,w,h))
    bubble_cnts = sorted(bubble_cnts, key=lambda b: (b[1],b[0]))
    return bubble_cnts

# ======================
# 7️⃣ EXTRACT STUDENT ID
# ======================
def extract_student_id(thresh_img):
    y1,y2,x1,x2 = student_id_area
    roi = thresh_img[y1:y2, x1:x2]
    h, w = roi.shape
    digits = []
    num_digits = w//digit_width
    for d in range(num_digits):
        digit_col = roi[:,d*digit_width:(d+1)*digit_width]
        counts = []
        for i in range(10):
            row_start = i*digit_height
            row_end = row_start + digit_height
            bubble = digit_col[row_start:row_end,:]
            counts.append(cv2.countNonZero(bubble))
        digits.append(str(np.argmax(counts)))
    return int("".join(digits))

# ======================
# 8️⃣ GRADE SHEETS
# ======================
results = []

for idx, thresh in enumerate(processed_images):
    student_marks = {}
    bubbles = get_sorted_bubbles(thresh)
    student_id = extract_student_id(thresh)
    question_count = len(answer_key)

    for q in range(question_count):
        q_bubbles = bubbles[q*options_per_question:(q+1)*options_per_question]
        filled = [cv2.countNonZero(thresh[y:y+h, x:x+w]) for x,y,w,h in q_bubbles]

        if len(filled)==0:
            selected_option = "Not Detected"
            correct = False
        else:
            selected_idx = np.argmax(filled)
            selected_option = option_map[selected_idx]
            correct = selected_option==answer_key[q+1]

        student_marks[f"Q{q+1}"] = selected_option
        student_marks[f"Q{q+1}_Correct"] = int(correct)

    student_marks["Total"] = sum(student_marks[f"Q{q+1}_Correct"] for q in range(question_count))
    student_marks["Student_ID"] = student_id
    results.append(student_marks)

# ======================
# 9️⃣ SAVE CSV
# ======================
df = pd.DataFrame(results)
csv_path = "/content/OMR_Results_With_StudentID.csv"
df.to_csv(csv_path,index=False)
print(f"✅ CSV saved at: {csv_path}")

# ======================
# 10️⃣ CREATE VISUAL PREVIEW PDF
# ======================
pdf_path = "/content/OMR_Results_Preview_With_Wrong.pdf"
pdf = PdfPages(pdf_path)

for idx,img in enumerate(images):
    display_img = img.copy()
    thresh = processed_images[idx]
    bubbles = get_sorted_bubbles(thresh)
    student_id = extract_student_id(thresh)
    question_count = len(answer_key)

    for q in range(question_count):
        q_bubbles = bubbles[q*options_per_question:(q+1)*options_per_question]
        for x,y,w,h in q_bubbles:
            cv2.rectangle(display_img,(x,y),(x+w,y+h),(0,255,0),2)

        filled = [cv2.countNonZero(thresh[y:y+h, x:x+w]) for x,y,w,h in q_bubbles]
        if len(filled)>0:
            selected_idx = np.argmax(filled)
            selected_option = option_map[selected_idx]
            correct_answer = answer_key[q+1]
            color = (0,0,255) if selected_option==correct_answer else (0,255,255)
            x,y,w,h = q_bubbles[selected_idx]
            cv2.rectangle(display_img,(x,y),(x+w,y+h),color,3)

    display_img = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(8,10))
    plt.imshow(display_img)
    plt.axis('off')
    plt.title(f"Student ID: {student_id} - Total Marks: {df.loc[idx,'Total']}")
    pdf.savefig()
    plt.close()

pdf.close()
print(f"✅ PDF saved at: {pdf_path}")

temp_dir = "/content/OMR_Submission_Files"
os.makedirs(temp_dir, exist_ok=True)
shutil.copy(csv_path,temp_dir)
shutil.copy(pdf_path,temp_dir)
zip_path = "/content/OMR_Grading_Submission.zip"
shutil.make_archive("/content/OMR_Grading_Submission", 'zip', temp_dir)
print(f"✅ All files zipped: {zip_path}")

# this is like output
Drive already mounted at /content/drive; to attempt to forcibly remount, call drive.mount("/content/drive", force_remount=True).
✅ Found 13 images
✅ CSV saved at: /content/OMR_Results_With_StudentID.csv
✅ PDF saved at: /content/OMR_Results_Preview_With_Wrong.pdf
✅ All files zipped: /content/OMR_Grading_Submission.zip

# link to download 
from google.colab import files
files.download("/content/OMR_Grading_Submission.zip")
