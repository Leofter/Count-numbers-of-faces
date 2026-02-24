import cv2 # computer vision library
import numpy as np
import dlib # contains the pre-trained facial landmark detector

#conectar com a camera 
cap = cv2.VideoCapture(0)
#pegar as cordenadas e detectar a frente do rosto
detector = dlib.get_frontal_face_detector()

while True:
     #capturar cada frame da imagem
    ret,frame = cap.read()
    frame = cv2.flip(frame, 1)

    #converte os frames para a escala de cinza / Detectores de rosto funcionam melhor e mais rápido em escala de cinza.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    #conta a quantidade de rostos com um integrador 
    i=0
    for face in faces: 
        x,y = face.left(),face.top()
        x1,y1 = face.right(), face.bottom()
        cv2.rectangle(frame, (x,y), (x1,y1), (0,255,0), 2)

        #sempre que tem novas cordendas aumenta em 1 o contador
        i=i+1

        #adiciona uma box com um numero de rostos e em volta do rosto
        cv2.putText(frame, 'face num'+str(i), (x-10, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,225,0), 2)
        print (face, i)
        cv2.imshow('frame', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
