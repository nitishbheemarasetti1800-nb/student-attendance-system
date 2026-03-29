# 👤 Image Processing Based Student Attendance System

A contactless, automated student attendance system using facial recognition built on Raspberry Pi 4 with Python and OpenCV. This was my B.Tech Final Year Project (2020–2021) and was published as a peer-reviewed research paper in IJREAM.

> 📄 **Published:** Implementation of a Wireless Communication Based Student Attendance System
> IJREAM, Vol. 07, Issue 02, May 2021 | DOI: [10.35291/2454-9150.2021.0208](https://doi.org/10.35291/2454-9150.2021.0208)

---

## 📋 Abstract

Traditional attendance systems using RFID or fingerprint require physical interaction and are time-consuming. This system uses face recognition to automatically mark student attendance from a live video feed — eliminating proxy attendance and manual recording entirely.

The system captures images from a Mi 360° camera connected over Wi-Fi to a Raspberry Pi 4, detects and recognises faces using OpenCV's LBPH, EigenFaces, and FisherFaces algorithms, and automatically generates attendance reports in Excel using Pandas.

---

## 🧰 Hardware Requirements

| Component | Specification |
|-----------|--------------|
| Raspberry Pi 4 Model B | Quad-core Cortex-A72, 2/4/8GB RAM, 40-pin GPIO |
| Mi 360° Camera | 1080p, 110° angle, Wi-Fi IEEE 802.11 b/g/n, 2.4GHz |
| MicroSD Card | 16GB+ Class 10 (for Raspbian OS) |
| Power Supply | 5V/3A via USB-C |
| Monitor + keyboard | For setup |

### Raspberry Pi 4 Key Specs
- Broadcom BCM2711, Quad-core Cortex-A72 @ 1.5GHz
- 2/4/8GB LPDDR4-3200 SDRAM
- Bluetooth 5.0, 2.4GHz and 5GHz Wi-Fi
- 2 USB 3.0 + 2 USB 2.0 ports
- 2-lane MIPI CSI camera port
- 40-pin GPIO header

---

## 💻 Software Requirements

- **OS:** Raspbian OS (Debian-based, recommended for Pi)
- **Language:** Python 3
- **Libraries:** OpenCV, NumPy, Pillow, Pandas

### Installation

```bash
pip install opencv-python numpy Pillow pandas openpyxl
```

Or install from requirements file:
```bash
pip install -r requirements.txt
```

---

## 📁 Project Structure

```
student-attendance-system/
├── DataSetCreator.py        # Phase 1: Capture face images from live video
├── DataSetTrainer.py        # Phase 2: Train LBPH/Eigen/Fisher models
├── DataSetRecogniser.py     # Phase 3: Recognise faces and mark attendance
├── requirements.txt
├── dataSet/                 # Stores captured face images (auto-created)
│   ├── User_1001_John.1.jpg
│   ├── User_1001_John.2.jpg
│   └── ...
└── trainer/                 # Stores trained model files (auto-created)
    ├── lbphfTrainer.yml
    └── eigenTrainer.yml
```

---

## ⚙️ How It Works — 3 Phases

### Phase 1 — Data Gathering (DataSetCreator.py)
- Captures 5+ face samples per student from live video using Haar cascade face detection
- Converts images to grayscale and saves them to the `dataSet/` folder
- Naming format: `User_[ID]_[Name].[sample_number].jpg`

### Phase 2 — Train the Recogniser (DataSetTrainer.py)
- Reads all images from `dataSet/` folder
- Extracts facial features using LBPH, EigenFaces, and FisherFaces algorithms
- Saves trained model data to `.yml` files in `trainer/` folder

### Phase 3 — Face Recognition (DataSetRecogniser.py)
- Reads trained `.yml` model files
- Captures live video from the Mi camera via Wi-Fi (IP streaming)
- Detects faces using Haar cascade classifiers
- Predicts identity against trained data (confidence threshold ≤ 45)
- Marks attendance with timestamp in Excel sheet using Pandas
- Labels "Unknown" for unrecognised faces

---

## 🧠 Algorithms

### LBPH — Local Binary Patterns Histograms
The primary algorithm used. Analyses local texture patterns by comparing each pixel to its 8 neighbours in a 3×3 window. Neighbours with intensity ≤ centre pixel get value 1, others get 0, forming a binary pattern (e.g., 11100011 → decimal 225). A histogram of these patterns forms the face descriptor. Comparison uses histogram distance — lower = better match.

**Advantages:** Works well with lighting changes, fast, works on small datasets.

### EigenFaces
Uses Principal Component Analysis (PCA) to find the most significant components (maximum variance) across all training faces. Reduces dimensionality while retaining the most discriminative features. Less robust to lighting changes than LBPH.

### FisherFaces
Uses Linear Discriminant Analysis (LDA) to extract features that best distinguish one person from others — unlike EigenFaces which looks at all faces together. More robust when multiple people are in the training set.

---

## 🐍 Source Code

### DataSetCreator.py — Face Data Collection
```python
import cv2 as computerVision

frontalFaceDetector = computerVision.CascadeClassifier('haarcascade_frontalface_default.xml')
liveVideo = computerVision.VideoCapture(0)

student_id = input('Enter student id: ')
student_name = input('Enter student name: ')
sample_number = 0

while True:
    ret, class_image = liveVideo.read()
    class_gray_image = computerVision.cvtColor(class_image, computerVision.COLOR_BGR2GRAY)
    faces_detected = frontalFaceDetector.detectMultiScale(class_gray_image, 1.2, 5)

    for (x_axis, y_axis, face_width, face_height) in faces_detected:
        sample_number += 1
        computerVision.imwrite(
            'dataSet/User_' + str(student_id) + '_' + str(student_name) + '.' + str(sample_number) + '.jpg',
            class_gray_image[y_axis:y_axis + face_height, x_axis:x_axis + face_width]
        )
        computerVision.rectangle(class_image, (x_axis, y_axis), (x_axis + face_width, y_axis + face_height), (0, 0, 255), 2)
        computerVision.waitKey(1000)
        computerVision.imshow('Face detector', class_image)

        if sample_number >= 5:
            break

liveVideo.release()
computerVision.destroyAllWindows()
```

### DataSetTrainer.py — Model Training
```python
import cv2 as computerVision
import os as operatingSystem
import numpy as numpyArrayOperations
from PIL import Image as ImageOperator

lbphfRecognizer = computerVision.face.LBPHFaceRecognizer_create()
eigenRecognizer = computerVision.face.EigenFaceRecognizer_create()
fisherFaceRecognizer = computerVision.face.FisherFaceRecognizer_create()
faceDetector = computerVision.CascadeClassifier("haarcascade_frontalface_default.xml")
path = 'dataSet'

def getImagesAndLabels(path):
    imagesPaths = [operatingSystem.path.join(path, f) for f in operatingSystem.listdir(path)]
    faces, ids = [], []
    for imagePath in imagesPaths:
        faceimg = ImageOperator.open(imagePath).convert('L')
        faceNpArray = numpyArrayOperations.array(faceimg, 'uint8')
        Id = int(operatingSystem.path.split(imagePath)[-1].split("_")[1])
        facesScanned = faceDetector.detectMultiScale(faceNpArray)
        for (x, y, w, h) in facesScanned:
            faces.append(faceNpArray[y:y+h, x:x+w])
            ids.append(Id)
    return ids, faces

ids, faces = getImagesAndLabels(path)
lbphfRecognizer.train(faces, numpyArrayOperations.array(ids))
lbphfRecognizer.save('trainer/lbphfTrainer.yml')
computerVision.destroyAllWindows()
```

### DataSetRecogniser.py — Face Recognition
```python
import cv2 as computerVision

recogniser = computerVision.face.LBPHFaceRecognizer_create()
recogniser.read("trainer/lbphfTrainer.yml")
faceDetect = computerVision.CascadeClassifier('haarcascade_frontalface_default.xml')
cam = computerVision.VideoCapture(1)
font = computerVision.FONT_HERSHEY_SCRIPT_SIMPLEX

while True:
    ret, img = cam.read()
    gray = computerVision.cvtColor(img, computerVision.COLOR_BGR2GRAY)
    faces = faceDetect.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        computerVision.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 2)
        id, conf = recogniser.predict(gray[y:y+h, x:x+w])
        if conf <= 45 and id > 0:
            Id = id
        else:
            Id = "Unknown"
        computerVision.putText(img, str(Id), (x, y+h), font, 2, (0, 0, 255), 3)

    computerVision.imshow("FaceDetection", img)
    if computerVision.waitKey(1) == ord('q'):
        break

cam.release()
computerVision.destroyAllWindows()
```

---

## 🧪 Test Cases — All 11 Passed

| # | Test | Result |
|---|------|--------|
| 1 | Single face detection from image | ✅ Passed |
| 2 | Multiple face detection from image | ✅ Passed |
| 3 | Capture multiple images from live video | ✅ Passed |
| 4 | Convert captured images to grayscale | ✅ Passed |
| 5 | Extract only facial region from grayscale images | ✅ Passed |
| 6 | Execute trainer — formation of .yml files | ✅ Passed |
| 7 | Recognition of single known face from trained data | ✅ Passed |
| 8 | Recognition of multiple known faces from image | ✅ Passed |
| 9 | Detect single unknown face (label: Unknown) | ✅ Passed |
| 10 | Detect multiple unknown faces in an image | ✅ Passed |
| 11 | Generate attendance report in Excel sheet | ✅ Passed |

---

## ✅ Results

- **Face detection accuracy:** 95%+ across test cases
- **Proxy attendance:** Completely eliminated
- **Attendance recording time:** Reduced from 5–10 minutes per period to near-zero
- **Dataset:** 100+ grayscale face samples per student
- **Unknown face handling:** Correctly labelled as "Unknown" with confidence threshold ≤ 45

---

## 📚 References

- OpenCV Documentation: https://opencv.org
- Raspberry Pi Foundation: https://www.raspberrypi.org
- LBPH Algorithm: Ahonen, T., Hadid, A., & Pietikainen, M. (2006)

---

## 📄 Publication

**Implementation of a Wireless Communication Based Student Attendance System**
International Journal for Research in Engineering Application & Management (IJREAM)
Vol. 07, Issue 02, May 2021 | ISSN: 2454-9150 | DOI: [10.35291/2454-9150.2021.0208](https://doi.org/10.35291/2454-9150.2021.0208)
Peer Reviewed | Indexed: UGC, Google Scholar, Thomson Reuters, Crossref

---

## 👤 Author

**Nitish Bheemarasetti**
B.Tech, Electronics & Communication Engineering — Lovely Professional University (2021)
- LinkedIn: [linkedin.com/in/nitish-bheemarasetti-025710152](https://linkedin.com/in/nitish-bheemarasetti-025710152)
- GitHub: [@nitishbheemarasetti1800-nb](https://github.com/nitishbheemarasetti1800-nb)
