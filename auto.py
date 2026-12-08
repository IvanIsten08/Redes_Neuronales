# auto.py
import math
import numpy as np
from red_neuronal import RedNeuronal

def interseccion_rayo_segmento(origen, direccion, p1, p2):
    v1 = origen - p1
    v2 = p2 - p1
    v3 = np.array([-direccion[1], direccion[0]])
    
    dot = np.dot(v2, v3)
    if abs(dot) < 1e-8:
        return None
        
    # Producto cruz 2D explícito: v2.x * v1.y - v2.y * v1.x
    cruz_2d = (v2[0] * v1[1]) - (v2[1] * v1[0])
    t1 = cruz_2d / dot
    t2 = np.dot(v1, v3) / dot
    
    if t1 >= 0.0 and 0.0 <= t2 <= 1.0:
        return t1
    return None


class Auto:
    # 7 sensores: cubren desde -90° (izquierda perpendicular) hasta +90° (derecha perpendicular)
    ANGULOS_SENSORES = [-90, -60, -30, 0, 30, 60, 90]
    ALCANCE_SENSOR = 180.0
    ARQUITECTURA = (8, 6, 2)  # 7 sensores + velocidad actual -> 6 ocultas -> (giro, velocidad)

    def __init__(self, pista, cromosoma=None):
        self.pista = pista
        self.cerebro = RedNeuronal(arquitectura=self.ARQUITECTURA)
        if cromosoma is not None:
            self.cerebro.cargar_cromosoma(cromosoma)
        self.reiniciar()

    def reiniciar(self, ruido_inicio=True):
        desp_y = np.random.uniform(-18.0, 18.0) if ruido_inicio else 0.0
        variacion_ang = np.random.uniform(-0.18, 0.18) if ruido_inicio else 0.0
        
        self.pos = self.pista.inicio_pos.copy() + np.array([0.0, desp_y])
        self.angulo = self.pista.inicio_angulo + variacion_ang
        self.vel_min = 1.0
        self.vel_max = 4.8
        self.velocidad = 2.2
        
        self.vivo = True
        self.distancia_recorrida = 0.0
        self.checkpoints_cruzados = 0
        self.indice_checkpoint_actual = 0
        self.pasos_sin_progreso = 0
        self.pasos_totales = 0
        
        self.lecturas_proximidad = [0.0] * len(self.ANGULOS_SENSORES)
        self.puntos_impacto = []
        self.actualizar_sensores()

    def actualizar_sensores(self):
        self.lecturas_proximidad = []
        self.puntos_impacto = []
        
        for ang_deg in self.ANGULOS_SENSORES:
            ang_rad = self.angulo + math.radians(ang_deg)
            direccion = np.array([math.cos(ang_rad), math.sin(ang_rad)])
            
            dist_min = self.ALCANCE_SENSOR
            for p1, p2 in self.pista.segmentos:
                d = interseccion_rayo_segmento(self.pos, direccion, p1, p2)
                if d is not None and d < dist_min:
                    dist_min = d
                    
            # Codificación de proximidad: 1.0 = pared encima, 0.0 = camino libre
            proximidad = 1.0 - (dist_min / self.ALCANCE_SENSOR)
            self.lecturas_proximidad.append(proximidad)
            self.puntos_impacto.append(self.pos + direccion * dist_min)

    def _verificar_colision_segmento(self, pos_anterior, pos_nueva, p1, p2):
        def ccw(A, B, C):
            return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])
        return (ccw(pos_anterior, p1, p2) != ccw(pos_nueva, p1, p2)) and \
               (ccw(pos_anterior, pos_nueva, p1) != ccw(pos_anterior, pos_nueva, p2))

    def actualizar(self):
        if not self.vivo:
            return
            
        self.pasos_totales += 1
        self.pasos_sin_progreso += 1
        
        # 1. Entradas: 7 lecturas de proximidad + velocidad normalizada
        vel_norm = (self.velocidad - self.vel_min) / (self.vel_max - self.vel_min)
        entradas = self.lecturas_proximidad + [vel_norm]
        
        # 2. Inferencia de la Red Neuronal
        giro, control_vel = self.cerebro.forward(entradas)
        
        # 3. Actualizar ángulo y velocidad objetivo instantánea
        self.angulo += giro * 0.17
        vel_objetivo = self.vel_min + ((control_vel + 1.0) * 0.5) * (self.vel_max - self.vel_min)
        self.velocidad = 0.7 * self.velocidad + 0.3 * vel_objetivo
        
        pos_anterior = self.pos.copy()
        self.pos += np.array([
            math.cos(self.angulo) * self.velocidad,
            math.sin(self.angulo) * self.velocidad
        ])
        self.distancia_recorrida += self.velocidad
        
        # 4. Verificar checkpoints
        if self.pista.checkpoints:
            cp_p1, cp_p2 = self.pista.checkpoints[self.indice_checkpoint_actual]
            if self._verificar_colision_segmento(pos_anterior, self.pos, cp_p1, cp_p2):
                self.checkpoints_cruzados += 1
                self.indice_checkpoint_actual = (self.indice_checkpoint_actual + 1) % len(self.pista.checkpoints)
                self.pasos_sin_progreso = 0

        # 5. Actualizar sensores y verificar colisiones
        self.actualizar_sensores()
        dist_minima_actual = (1.0 - max(self.lecturas_proximidad)) * self.ALCANCE_SENSOR
        if dist_minima_actual < 8.0:
            self.vivo = False
            return
            
        for p1, p2 in self.pista.segmentos:
            if self._verificar_colision_segmento(pos_anterior, self.pos, p1, p2):
                self.vivo = False
                return
                
        if self.pasos_sin_progreso > 160:
            self.vivo = False

    def calcular_aptitud(self):
        return (self.checkpoints_cruzados * 1000.0) + self.distancia_recorrida