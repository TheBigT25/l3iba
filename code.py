import cv2
import pytesseract
import pyttsx3
import time
import pandas as pd


engine = pyttsx3.init()

def speak(text):
    print("🗣️", text)
    engine.say(text)
    engine.runAndWait()


try:
    df = pd.read_csv("ref-des-medicaments-cnops-2014.csv", dtype=str, encoding="cp1252")
    df['NOM_LOW'] = df['NOM'].astype(str).str.lower()
    speak("Base de données des médicaments chargée avec succès.")
except Exception as e:
    speak("Erreur lors du chargement de la base de données.")
    print(e)
    exit()


def search_exact(query):
    q = query.strip().lower()
    result = df[df['NOM_LOW'] == q]
    return result

def search_partial(query):
    q = query.strip().lower()
    result = df[df['NOM_LOW'].str.contains(q, na=False)]
    return result

def display_results(result):
    """Affiche et lit les résultats de manière lisible."""
    for index, row in result.iterrows():
        print("-" * 40)
        for col in df.columns[:-1]:  
            print(f"{col}: {row[col]}")
        print("-" * 40)
   
    speak(f"Information trouvée pour {result.iloc[0]['NOM']}")


def preprocess_image(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, threshold_img = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    return threshold_img

def detect_med_name_and_highlight(frame):
    threshold_img = preprocess_image(frame)
    data = pytesseract.image_to_data(threshold_img, output_type=pytesseract.Output.DICT)

    max_font_size = 0
    med_name = ""
    best_index = -1

    for i, word in enumerate(data['text']):
        word_clean = word.strip()
        if word_clean.isalpha() and word_clean[0].isupper() and len(word_clean) > 3:
            font_size = int(data['height'][i])
            if font_size > max_font_size:
                max_font_size = font_size
                med_name = word_clean
                best_index = i

    if best_index != -1:
        x, y = data['left'][best_index], data['top'][best_index]
        w, h = data['width'][best_index], data['height'][best_index]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    return frame, med_name if med_name else None


pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    speak("Erreur : impossible d'accéder à la caméra.")
    exit()

speak("Assistant médicament démarré. Montrez une boîte devant la caméra.")

last_check = time.time()
cooldown = 10  

while True:
    ret, frame = cap.read()
    if not ret:
        print("Erreur : impossible de lire l'image depuis la caméra.")
        break

    frame, med_name = detect_med_name_and_highlight(frame)
    cv2.imshow("Assistant Médicament - Appuyez sur Q pour quitter", frame)

    if time.time() - last_check > 3 and med_name:
        print(f"[INFO] Nom détecté : {med_name}")
        speak(f"Nom détecté : {med_name}")

        
        exact_result = search_exact(med_name)
        if not exact_result.empty:
            print("\n✅ Résultat EXACT trouvé :")
            display_results(exact_result)
        else:
            partial_result = search_partial(med_name)
            if not partial_result.empty:
                print("\nℹ Aucun résultat EXACT, mais résultats PARTIELS trouvés :")
                display_results(partial_result)
            else:
                speak(f"Aucun médicament correspondant trouvé pour {med_name}.")
                print("\n❌ Aucun médicament trouvé.")

        last_check = time.time() + cooldown 

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
