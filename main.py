import cv2
import mediapipe as mp
import random
import math
import numpy as np
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


WIDTH, HEIGHT = 1000, 700
FPS = 30
TRAIL_LENGTH = 10 


mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


class Fruit:
    def __init__(self, x=None, y=None, is_cut=False, color=None):
        self.size = random.randint(30, 45)
        self.x = x if x is not None else random.randint(100, WIDTH - 100)
        self.y = y if y is not None else HEIGHT + self.size
        
        
        if not is_cut:
            self.speed_y = random.uniform(-15, -22) 
            self.speed_x = random.uniform(-3, 3)
            self.color = (random.randint(50, 255), random.randint(50, 255), 0) 
        else:
            
            self.speed_y = random.uniform(-5, 5)
            self.speed_x = random.uniform(-10, 10)
            self.color = color
            
        self.gravity = 0.6
        self.is_cut = is_cut

    def move(self):
        self.x += self.speed_x
        self.y += self.speed_y
        self.speed_y += self.gravity

    def draw(self, img):
        if self.is_cut:
            
            cv2.circle(img, (int(self.x), int(self.y)), self.size // 2, self.color, cv2.FILLED)
        else:
            
            cv2.circle(img, (int(self.x), int(self.y)), self.size, self.color, cv2.FILLED)
            cv2.circle(img, (int(self.x) - 10, int(self.y) - 10), self.size // 3, (255, 255, 255), cv2.FILLED)


fruits = []
cut_fruits = []
trail_points = []
score = 0

cap = cv2.VideoCapture(1)

cap.set(3, WIDTH)
cap.set(4, HEIGHT)

print("Game đang khởi động... Đưa tay trước camera để chơi!")

while cap.isOpened():
    success, img = cap.read()
    if not success: break
    
    img = cv2.flip(img, 1)
    
    small_img = cv2.resize(img, (0, 0), fx=0.5, fy=0.5)
    img_rgb = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    
    blade_pos = None

   
    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
          
            lm8 = hand_lms.landmark[8]
            blade_pos = (int(lm8.x * WIDTH), int(lm8.y * HEIGHT))
            
            
            trail_points.append(blade_pos)
            if len(trail_points) > TRAIL_LENGTH:
                trail_points.pop(0)
    else:
        if trail_points: trail_points.pop(0)

    
    if len(trail_points) > 2:

        for i in range(1, len(trail_points)):
            thickness = int(i * 1.5)
           
            cv2.line(img, trail_points[i-1], trail_points[i], (255, 255, 255), max(1, thickness))
            cv2.line(img, trail_points[i-1], trail_points[i], (0, 255, 255), max(1, thickness // 2))


    if random.random() < 0.1: 
        fruits.append(Fruit())

  
    for f in fruits[:]:
        f.move()
        f.draw(img)
        
      
        if blade_pos:
            dist = math.hypot(blade_pos[0] - f.x, blade_pos[1] - f.y)
            if dist < f.size + 20:
                score += 1
                
                cut_fruits.append(Fruit(f.x, f.y, is_cut=True, color=f.color))
                cut_fruits.append(Fruit(f.x + 20, f.y, is_cut=True, color=f.color))
                fruits.remove(f)
                continue
        
        if f.y > HEIGHT + 50:
            fruits.remove(f)

    for cf in cut_fruits[:]:
        cf.move()
        cf.draw(img)
        if cf.y > HEIGHT + 50:
            cut_fruits.remove(cf)

  
    cv2.putText(img, f"SCORE: {score}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 10)
    cv2.putText(img, f"SCORE: {score}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 3)
    
    cv2.imshow("Fruit Ninja Python - bac sy lap trinh", img)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()