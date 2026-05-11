import numpy as np
import cv2
import matplotlib.pyplot as plt
import os


def image_load(image_path):
    """
    Charge une image et détecte automatiquement si elle est Grise ou RGB.
    Utilise image_path de manière dynamique.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"L'image n'a pas été trouvée : {image_path}")

    # Lecture de l'image (format BGR par défaut pour OpenCV)
    img = cv2.imread(image_path)
    
    # Assertion pour valider le chargement
    assert img is not None, f"Erreur : Impossible de lire le fichier {image_path}"

    # Vérification si l'image est grise ou couleur
    # (On vérifie si les canaux sont identiques ou s'il n'y a qu'un canal)
    if len(img.shape) < 3 or (img[:,:,0] == img[:,:,1]).all():
        # Chargement forcé en niveaux de gris (1 canal)
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        print(f"Image chargée en mode : Niveaux de gris -> {image_path}")
    else:
        # Conversion BGR vers RGB pour un affichage correct
        image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        print(f"Image chargée en mode : RGB -> {image_path}")
        
    return image

# --- 2. FONCTIONS DE CONVOLUTION  ---

def convolve_channel(image, kernel):
    """
    Applique la convolution sur un canal unique.
    """
    img_height, img_width = image.shape
    k_h, k_w = kernel.shape
    
    # Padding automatique basé sur la taille du noyau
    pad_h, pad_w = k_h // 2, k_w // 2
    padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    
    output = np.zeros_like(image, dtype=np.float32)

    # Algorithme de convolution
    for i in range(img_height):
        for j in range(img_width):
            region = padded_image[i:i + k_h, j:j + k_w]
            output[i, j] = np.sum(region * kernel)
            
    return output

def apply_convolution(image, kernel):
    """
    Gère les dimensions Gris/RGB et applique le noyau.
    """
    assert kernel.shape[0] % 2 == 1, "Le noyau doit être de taille impaire"
    assert kernel.shape[0] == kernel.shape[1], "Le noyau doit être carré"

    if len(image.shape) == 3: 
        output = np.zeros_like(image, dtype=np.float32)
        for c in range(3):
            output[:, :, c] = convolve_channel(image[:, :, c], kernel)
    else:  # Image Grise
        output = convolve_channel(image, kernel)

    # Normalisation des pixels entre 0 et 255
    return np.clip(output, 0, 255).astype(np.uint8)

# --- 3. DÉFINITION DES NOYAUX ---

blur_kernel = np.ones((3, 3)) / 9
sobel_h = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
sobel_v = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

# --- 4. EXÉCUTION PRINCIPALE ---

def main():
    # Liste des images à traiter (Vérifiez les noms de vos fichiers !)
    images_a_tester = ['goldhill.jpg', 'gray.jpg'] 
    
    for filename in images_a_tester:
        try:
            print(f"\nTraitement en cours : {filename}")
            original = image_load(filename)
            
            # Application des différents filtres
            results = {
                "Flou": apply_convolution(original, blur_kernel),
                "Sobel H": apply_convolution(original, sobel_h),
                "Sobel V": apply_convolution(original, sobel_v)
            }

            # Affichage des résultats (Scannabilité accrue)
            plt.figure(figsize=(16, 4))
            
            # Affichage Original
            plt.subplot(1, 4, 1)
            plt.imshow(original, cmap='gray' if len(original.shape) == 2 else None)
            plt.title(f"Original ({filename})")
            plt.axis('off')

            # Affichage des filtres
            for idx, (name, img_res) in enumerate(results.items(), start=2):
                plt.subplot(1, 4, idx)
                plt.imshow(img_res, cmap='gray' if len(img_res.shape) == 2 else None)
                plt.title(name)
                plt.axis('off')
            
            plt.tight_layout()
            plt.show()

        except Exception as e:
            print(f"Erreur avec le fichier {filename} : {e}")

if __name__ == "__main__":
    main()