# pista.py
import numpy as np

class Pista:
    """
    Representa una pista 2D mediante segmentos de recta (paredes exteriores e interiores)
    y líneas de control (checkpoints) para medir el progreso real del auto.
    """
    def __init__(self, pared_exterior, pared_interior, inicio_pos, inicio_angulo, checkpoints=None):
        self.pared_exterior = pared_exterior
        self.pared_interior = pared_interior
        self.inicio_pos = np.array(inicio_pos, dtype=float)
        self.inicio_angulo = float(inicio_angulo)  # En radianes
        
        # Construimos la lista completa de segmentos (paredes)
        self.segmentos = []
        self._agregar_poligono(pared_exterior)
        if pared_interior:
            self._agregar_poligono(pared_interior)
            
        self.checkpoints = checkpoints if checkpoints is not None else []

    def _agregar_poligono(self, puntos):
        n = len(puntos)
        for i in range(n):
            p1 = np.array(puntos[i], dtype=float)
            p2 = np.array(puntos[(i + 1) % n], dtype=float)
            self.segmentos.append((p1, p2))

    @staticmethod
    def crear_pista_circuito():
        """Pista de entrenamiento con curvas diagonales a derecha e izquierda."""
        exterior = [
            (80, 80), (460, 80), (520, 160), (740, 160),
            (740, 530), (340, 530), (280, 440), (80, 440)
        ]
        interior = [
            (200, 200), (400, 200), (460, 280), (620, 280),
            (620, 410), (400, 410), (340, 320), (200, 320)
        ]
        checkpoints = [
            ((320, 80), (320, 200)),
            ((590, 160), (590, 280)),
            ((740, 345), (620, 345)),
            ((510, 530), (510, 410)),
            ((210, 440), (210, 320)),
            ((80, 260), (200, 260)),
        ]
        return Pista(exterior, interior, inicio_pos=(220, 140), inicio_angulo=0.0, checkpoints=checkpoints)

    @staticmethod
    def crear_pista_prueba():
        """Pista de prueba (Horquilla cerrada) no vista durante el entrenamiento."""
        exterior = [
            (80, 80), (740, 80), (740, 270), (500, 270),
            (500, 350), (740, 350), (740, 540), (80, 540)
        ]
        interior = [
            (200, 190), (620, 190), (620, 195), (370, 195),
            (370, 425), (620, 425), (620, 430), (200, 430)
        ]
        checkpoints = [
            ((420, 80), (420, 190)),
            ((740, 175), (620, 192)),
            ((500, 310), (370, 310)),
            ((740, 445), (620, 428)),
            ((420, 430), (420, 540)),
            ((200, 310), (80, 310)),
        ]
        return Pista(exterior, interior, inicio_pos=(230, 135), inicio_angulo=0.0, checkpoints=checkpoints)

    @staticmethod
    def crear_pista_entrenamiento_2():
        """Segunda pista de entrenamiento con retorno cerrado en U y curvas de 90°."""
        exterior = [
            (80, 80), (720, 80), (720, 290), (300, 290),
            (300, 350), (720, 350), (720, 530), (80, 530)
        ]
        interior = [
            (200, 185), (605, 185), (605, 190), (190, 190),
            (190, 435), (605, 435), (605, 440), (200, 440)
        ]
        checkpoints = [
            ((420, 80), (420, 185)),
            ((720, 188), (605, 188)),
            ((420, 190), (420, 290)),
            ((300, 320), (190, 320)),
            ((420, 440), (420, 530)),
            ((80, 310), (200, 310)),
        ]
        return Pista(exterior, interior, inicio_pos=(230, 132), inicio_angulo=0.0, checkpoints=checkpoints)