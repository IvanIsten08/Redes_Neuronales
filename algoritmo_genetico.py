# algoritmo_genetico.py
import numpy as np

class AlgoritmoGenetico:
    """
    Motor de Algoritmo Genético con codificación real para neuroevolución.
    Implementa Elitismo, Selección por Torneo, Cruza Aritmética y Mutación Gaussiana.
    """
    def __init__(
        self,
        tam_poblacion=40,
        num_genes=56,
        tasa_mutacion=0.12,
        intensidad_mutacion=0.35,
        elitismo_pct=0.10,
        tam_torneo=4
    ):
        self.tam_poblacion = int(tam_poblacion)
        self.num_genes = int(num_genes)
        self.tasa_mutacion = float(tasa_mutacion)
        self.intensidad_mutacion = float(intensidad_mutacion)
        self.elitismo_pct = float(elitismo_pct)
        self.tam_torneo = int(tam_torneo)

        self.generacion = 0
        self.poblacion = self.inicializar_poblacion()
        self.historial_max = []
        self.historial_prom = []
        self.mejor_cromosoma = self.poblacion[0].copy()
        self.mejor_aptitud = -np.inf

    def inicializar_poblacion(self):
        """Genera la población inicial aleatoria en [-1, 1] para garantizar diversidad."""
        return [np.random.uniform(-1.0, 1.0, self.num_genes) for _ in range(self.tam_poblacion)]

    def actualizar_parametros(self, tam_poblacion=None, tasa_mutacion=None, elitismo_pct=None):
        """Permite ajustar los hiperparámetros en vivo desde la interfaz gráfica."""
        if tam_poblacion is not None:
            self.tam_poblacion = max(4, int(tam_poblacion))
        if tasa_mutacion is not None:
            self.tasa_mutacion = float(tasa_mutacion)
        if elitismo_pct is not None:
            self.elitismo_pct = float(elitismo_pct)

    def _seleccionar_torneo(self, aptitudes):
        """Selecciona un progenitor mediante torneo de tamaño k."""
        indices = np.random.choice(len(self.poblacion), size=min(self.tam_torneo, len(self.poblacion)), replace=False)
        mejor_idx = indices[np.argmax([aptitudes[i] for i in indices])]
        return self.poblacion[mejor_idx]

    def _cruzar(self, padre1, padre2):
        """
        Cruza combinada para cromosomas reales:
        Mezcla interpolación aritmética (BLX/alpha) y herencia por gen.
        """
        alpha = np.random.uniform(0.2, 0.8)
        mascara = np.random.rand(self.num_genes) < 0.5
        hijo = np.where(mascara, alpha * padre1 + (1 - alpha) * padre2, (1 - alpha) * padre1 + alpha * padre2)
        return hijo

    def _mutar(self, cromosoma):
        """Aplica mutación gaussiana sobre los genes seleccionados según la tasa de mutación."""
        mutado = cromosoma.copy()
        mascara = np.random.rand(self.num_genes) < self.tasa_mutacion
        ruido = np.random.normal(0.0, self.intensidad_mutacion, size=self.num_genes)
        mutado[mascara] += ruido[mascara]
        # Mantenemos los pesos acotados para evitar saturación extrema de tanh
        return np.clip(mutado, -4.0, 4.0)

    def evolucionar(self, aptitudes):
        """
        Recibe la lista de aptitudes (fitness) evaluadas en la simulación,
        registra estadísticas y genera la siguiente población.
        """
        aptitudes = np.array(aptitudes, dtype=float)
        
        # 1. Ordenar individuos de mayor a menor aptitud
        indices_ordenados = np.argsort(aptitudes)[::-1]
        poblacion_ordenada = [self.poblacion[i] for i in indices_ordenados]
        aptitudes_ordenadas = aptitudes[indices_ordenados]

        # 2. Registrar estadísticas de la generación actual
        max_actual = float(aptitudes_ordenadas[0])
        prom_actual = float(np.mean(aptitudes_ordenadas))
        self.historial_max.append(max_actual)
        self.historial_prom.append(prom_actual)

        if max_actual > self.mejor_aptitud:
            self.mejor_aptitud = max_actual
            self.mejor_cromosoma = poblacion_ordenada[0].copy()

        # 3. Elitismo: conservar intactos los mejores individuos
        num_elite = max(1, int(round(self.tam_poblacion * self.elitismo_pct)))
        num_elite = min(num_elite, self.tam_poblacion)
        nueva_poblacion = [ind.copy() for ind in poblacion_ordenada[:num_elite]]

        # 4. Selección, Cruza y Mutación para completar el resto de la población
        while len(nueva_poblacion) < self.tam_poblacion:
            padre1 = self._seleccionar_torneo(aptitudes)
            padre2 = self._seleccionar_torneo(aptitudes)
            hijo = self._cruzar(padre1, padre2)
            hijo = self._mutar(hijo)
            nueva_poblacion.append(hijo)

        self.poblacion = nueva_poblacion
        self.generacion += 1
        return max_actual, prom_actual


# --- Prueba rápida en consola (simula 15 generaciones sin ventana gráfica) ---
if __name__ == "__main__":
    from pista import Pista
    from auto import Auto

    pista = Pista.crear_pista_circuito()
    ag = AlgoritmoGenetico(tam_poblacion=35, num_genes=56, tasa_mutacion=0.15, elitismo_pct=0.10)

    print("Iniciando entrenamiento rápido de prueba (15 generaciones)...")
    for gen in range(15):
        autos = [Auto(pista, cromosoma=crom) for crom in ag.poblacion]
        
        # Simulamos hasta que todos choquen o lleguen a 1200 frames
        for _ in range(1200):
            vivos = 0
            for auto in autos:
                if auto.vivo:
                    auto.actualizar()
                    vivos += 1
            if vivos == 0:
                break

        aptitudes = [auto.calcular_aptitud() for auto in autos]
        max_fit, prom_fit = ag.evolucionar(aptitudes)
        print(f"Gen {gen:02d} | Aptitud Máx: {max_fit:7.1f} | Aptitud Prom: {prom_fit:7.1f}")