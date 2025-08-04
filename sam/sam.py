"""

https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth  <--- Download link for the SAM model weights 


"""





import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
from segment_anything import sam_model_registry, SamPredictor

def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6]) 
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)

def show_points(coords, labels, ax, marker_size=375):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)

# Load image
img = cv2.imread("C:\\Users\\s66\\Desktop\\Prasant\\yolo\\image seg pract\\sam\\bus.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Initialize SAM
SAM_CHECKPOINT = "C:\\Users\\s66\\Desktop\\Prasant\\yolo\\image seg pract\\weights\\sam_vit_h_4b8939.pth"
MODEL_TYPE = "vit_h"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(device=device)
predictor = SamPredictor(sam)
predictor.set_image(img)


input_point = np.array([
    [400, 300],  
    [100, 100],  
])
input_label = np.array([1, 0]) 

# Predict masks
masks, scores, _ = predictor.predict(
    point_coords=input_point,
    point_labels=input_label,
    multimask_output=True
)


best_idx = np.argmax(scores)
best_mask = masks[best_idx]

plt.figure(figsize=(10, 10))
plt.imshow(img)
show_mask(best_mask, plt.gca())
show_points(input_point, input_label, plt.gca())
plt.title(f"Best Mask (Score: {scores[best_idx]:.3f})", fontsize=14)
plt.axis('off')
plt.show()





# import torch
# import numpy as np
# import matplotlib.pyplot as plt
# import cv2
# from segment_anything import sam_model_registry, SamPredictor

# def show_mask(mask, ax, random_color=False):
#     if random_color:
#         color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
#     else:
#         color = np.array([30/255, 144/255, 255/255, 0.6])  # Blue with transparency
#     h, w = mask.shape[-2:]
#     mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
#     ax.imshow(mask_image)

# def show_points(coords, labels, ax, marker_size=375):
#     pos_points = coords[labels==1]
#     neg_points = coords[labels==0]
#     ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
#     ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)

# # Load image
# img = cv2.imread("C:\\Users\\s66\\Desktop\\Prasant\\yolo\\image seg pract\\sam\\bus.jpg")
# img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# # Initialize SAM model
# SAM_CHECKPOINT = "C:\\Users\\s66\\Desktop\\Prasant\\yolo\\image seg pract\\weights\\sam_vit_h_4b8939.pth"
# MODEL_TYPE = "vit_h"
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# if img is not None:
#     sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
#     sam.to(device=device)
    
#     predictor = SamPredictor(sam)
#     predictor.set_image(img)
    
#     # Define points and labels for the mask
#     input_point = np.array([[600, 500], [600, 200]])  # Example points
#     input_label = np.array([1, 0])  # Labels: 1 for positive, 0 for negative
    
#     # Predict multiple masks
#     masks, scores, _ = predictor.predict(
#         point_coords=input_point,
#         point_labels=input_label,
#         multimask_output=True
#     )
    
#     # Display all masks
#     fig, ax = plt.subplots(1, len(masks)+1, figsize=(20, 20))
    
#     # Show original image with points
#     ax[0].imshow(img)
#     show_points(input_point, input_label, ax[0])
#     ax[0].set_title("Input Image with Points", fontsize=12)
    
#     # Show each mask
#     for i, (mask, score) in enumerate(zip(masks, scores)):
#         ax[i+1].imshow(img)
#         show_mask(mask, ax[i+1])
#         show_points(input_point, input_label, ax[i+1])
#         ax[i+1].set_title(f"Mask {i+1}, Score: {score:.3f}", fontsize=12)
    
#     plt.tight_layout()
#     plt.show()