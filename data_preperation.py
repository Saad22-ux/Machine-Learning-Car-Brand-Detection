import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print(f"Version de TensorFlow : {tf.__version__}")

# 1. Chemins relatifs vers tes dossiers (puisque le script est à côté du dossier 'dataset')
chemin_train = 'dataset/Images/Train'
chemin_test = 'dataset/Images/Test'

# 2. Configuration du générateur pour l'entraînement (avec augmentation des données)
train_datagen = ImageDataGenerator(
    rescale=1./255,             # Normalisation des pixels entre 0 et 1
    rotation_range=20,          # Rotation aléatoire jusqu'à 20 degrés
    zoom_range=0.2,             # Zoom aléatoire
    horizontal_flip=True        # Effet miroir horizontal
)

# 3. Configuration du générateur pour le test (sans augmentation, juste normalisation)
test_datagen = ImageDataGenerator(rescale=1./255)

# 4. Chargement des images d'entraînement
print("\n--- Chargement des données d'entraînement ---")
train_generator = train_datagen.flow_from_directory(
    chemin_train,
    target_size=(224, 224),     # Redimensionnement requis pour ResNet50
    batch_size=32,              
    class_mode='categorical'    # Multi-classes (Audi, Lamborghini, Mercedes)
)

# 5. Chargement des images de test
print("\n--- Chargement des données de test ---")
test_generator = test_datagen.flow_from_directory(
    chemin_test,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# Vérification finale
print("\nClasses détectées et leurs indices :")
print(train_generator.class_indices)
print("\nMission accomplie pour le Membre 1 ! Les données sont prêtes pour le modèle.")