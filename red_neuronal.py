# red_neuronal.py
import numpy as np

class RedNeuronal:
    """
    Red Neuronal Multicapa (MLP) Feedforward con activación tanh.
    No utiliza backpropagation: sus pesos y sesgos se cargan desde un
    cromosoma de números reales evolucionado por un Algoritmo Genético.
    """
    def __init__(self, arquitectura=(6, 6, 2)):
        self.arquitectura = arquitectura
        self.pesos = []
        self.sesgos = []
        
        # Calculamos la cantidad total de genes (pesos + sesgos) necesarios
        self.num_genes = 0
        for i in range(len(arquitectura) - 1):
            n_ent = arquitectura[i]
            n_sal = arquitectura[i + 1]
            self.num_genes += (n_ent * n_sal) + n_sal
            
        # Inicializamos con un cromosoma aleatorio por defecto
        cromosoma_inicial = np.random.uniform(-1.0, 1.0, self.num_genes)
        self.cargar_cromosoma(cromosoma_inicial)

    def cargar_cromosoma(self, cromosoma):
        """
        Decodifica un vector 1D de números reales (cromosoma) en las matrices
        de pesos (W) y vectores de sesgos (b) de cada capa.
        """
        if len(cromosoma) != self.num_genes:
            raise ValueError(f"Se esperaban {self.num_genes} genes, se recibieron {len(cromosoma)}.")
        
        self.pesos = []
        self.sesgos = []
        indice = 0
        
        for i in range(len(self.arquitectura) - 1):
            n_ent = self.arquitectura[i]
            n_sal = self.arquitectura[i + 1]
            
            # Extraer matriz de pesos W
            tam_w = n_ent * n_sal
            W = cromosoma[indice : indice + tam_w].reshape((n_ent, n_sal))
            indice += tam_w
            
            # Extraer vector de sesgos b
            b = cromosoma[indice : indice + n_sal]
            indice += n_sal
            
            self.pesos.append(W)
            self.sesgos.append(b)

    def obtener_cromosoma(self):
        """
        Aplana todas las matrices de pesos y sesgos en un único vector 1D (cromosoma).
        Útil para guardar el mejor individuo en disco.
        """
        partes = []
        for W, b in zip(self.pesos, self.sesgos):
            partes.append(W.flatten())
            partes.append(b.flatten())
        return np.concatenate(partes)

    def forward(self, entradas):
        """
        Propagación hacia adelante (Forward Pass).
        entradas: array/lista de longitud arquitectura[0] (ej. 5 sensores + velocidad)
        retorna: array de longitud arquitectura[-1] con valores en [-1, 1]
        """
        activacion = np.array(entradas, dtype=float)
        
        for W, b in zip(self.pesos, self.sesgos):
            z = np.dot(activacion, W) + b
            activacion = np.tanh(z)
            
        return activacion


# --- Bloque de prueba rápida ---
if __name__ == "__main__":
    red = RedNeuronal(arquitectura=(6, 6, 2))
    print(f"Arquitectura: {red.arquitectura}")
    print(f"Longitud del cromosoma (genes reales): {red.num_genes}")
    
    # Simulamos 5 sensores normalizados + velocidad normalizada
    lectura_ejemplo = [0.8, 0.5, 0.2, 0.4, 0.9, 0.6]
    giro, aceleracion = red.forward(lectura_ejemplo)
    print(f"Decisión de prueba -> Giro: {giro:.4f}, Aceleración: {aceleracion:.4f}")