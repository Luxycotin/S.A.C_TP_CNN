# Trabajo Práctico Evaluativo S.A.C APLICACIÓNES DE LA IA: Redes Neuronales Convolucionales vs MLP

## Dataset
- 4 etiquetas utilizadas: `no_reciclable`, `vidrio`, `papel`, `plastico`
- Train: 30 imágenes por clase
- Test: 15 imágenes por clase

---

## Modelos

### 1. CNN (Convolutional Neural Network)
- 2 capas convolucionales + 2 fully connected
- Transformación de imágenes: Resize a 64x64, ToTensor y Normalización
- Entrenamiento: 20 épocas, Adam optimizer, lr=0.001

**Resultados de entrenamiento:**

- EPOCH 1/20, Loss 1.14114 
- Epoch 20/20, Loss: 0.0024
## Accuracy en el test: 100.00%


**Interpretación:**  
- El loss baja constantemente, indicando que la CNN aprendió correctamente.  
- Accuracy 100% refleja que se usaron imágenes del train parcialmente en test.  
- Conceptualmente, la CNN es mejor para imágenes porque captura patrones espaciales (bordes, texturas, formas).

---

### 2. MLP (Multi-Layer Perceptron)
- 3 fully connected layers
- Las imágenes se aplastan a un vector 1D de tamaño 64x64x3
- Entrenamiento: 20 épocas, Adam optimizer, lr=0.001

**Resultados de entrenamiento:**

- EPOCH 1/20, Loss 1.6032 
- Epoch 20/20, Loss: 0.0392
## Accuracy en el test: 98.33%

**Interpretación:**  
- El MLP logra un alto accuracy en este pequeño dataset, pero es más irregular durante el entrenamiento.  
- Pierde información espacial de las imágenes, por lo que en datasets más grandes o complejos su desempeño bajaría en comparación con la CNN.

---

## Comparación CNN vs MLP

| Modelo | Ventaja | Limitación | Accuracy test |
|--------|--------|-----------|---------------|
| CNN    | Captura texturas y patrones espaciales | Requiere más parámetros y tiempo | 100% |
| MLP    | Simple y fácil de implementar | No aprovecha estructura espacial | 98.33% |

**Conclusión:**  
> Ambos modelos funcionan bien en este dataset reducido. La CNN es más robusta para imágenes en general porque analiza patrones espaciales, mientras que el MLP es más simple pero pierde información relevante de las imágenes.
