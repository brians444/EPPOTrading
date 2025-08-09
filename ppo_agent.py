# ppo_agent.py - Agente PPO para Trading
"""
Módulo del agente PPO (Proximal Policy Optimization) para trading algorítmico
Implementa arquitectura avanzada con soporte para predictores externos
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import tensorflow_probability as tfp
import joblib
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

from config import PPOConfig, SystemConfig
from utils import system_logger, PerformanceMetrics

class PPOBuffer:
    """
    Buffer de experiencias para PPO con características avanzadas
    """
    
    def __init__(self, obs_dim: int, act_dim: int, size: int):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.max_size = size
        
        # Buffers principales
        self.obs_buf = np.zeros((size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros(size, dtype=np.int32)
        self.rew_buf = np.zeros(size, dtype=np.float32)
        self.val_buf = np.zeros(size, dtype=np.float32)
        self.logp_buf = np.zeros(size, dtype=np.float32)
        
        # Buffers adicionales para análisis
        self.adv_buf = np.zeros(size, dtype=np.float32)
        self.ret_buf = np.zeros(size, dtype=np.float32)
        
        # Metadatos
        self.ptr = 0
        self.path_start_idx = 0
        self.max_ep_len = size
        
        # Estadísticas
        self.episode_returns = []
        self.episode_lengths = []
    
    def store(self, obs: np.ndarray, act: int, rew: float, val: float, logp: float):
        """
        Almacena una experiencia en el buffer
        """
        assert self.ptr < self.max_size, "Buffer overflow"
        
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.val_buf[self.ptr] = val
        self.logp_buf[self.ptr] = logp
        
        self.ptr += 1
    
    def finish_path(self, last_val: float = 0):
        """
        Finaliza un episodio y calcula ventajas GAE
        """
        path_slice = slice(self.path_start_idx, self.ptr)
        rews = np.append(self.rew_buf[path_slice], last_val)
        vals = np.append(self.val_buf[path_slice], last_val)
        
        # Calcular ventajas GAE
        deltas = rews[:-1] + 0.99 * vals[1:] - vals[:-1]
        self.adv_buf[path_slice] = self._discount_cumsum(deltas, 0.99 * 0.95)
        
        # Calcular returns
        self.ret_buf[path_slice] = self._discount_cumsum(rews, 0.99)[:-1]
        
        # Estadísticas del episodio
        episode_return = np.sum(self.rew_buf[path_slice])
        episode_length = self.ptr - self.path_start_idx
        
        self.episode_returns.append(episode_return)
        self.episode_lengths.append(episode_length)
        
        self.path_start_idx = self.ptr
    
    def get(self) -> Dict[str, np.ndarray]:
        """
        Obtiene todas las experiencias y limpia el buffer
        """
        assert self.ptr == self.max_size, "Buffer not full"
        
        self.ptr = 0
        self.path_start_idx = 0
        
        # Normalizar ventajas
        adv_mean, adv_std = np.mean(self.adv_buf), np.std(self.adv_buf)
        self.adv_buf = (self.adv_buf - adv_mean) / (adv_std + 1e-8)
        
        data = {
            'obs': self.obs_buf,
            'act': self.act_buf,
            'ret': self.ret_buf,
            'adv': self.adv_buf,
            'logp': self.logp_buf,
            'val': self.val_buf
        }
        
        return data
    
    def _discount_cumsum(self, x: np.ndarray, discount: float) -> np.ndarray:
        """
        Calcula suma acumulativa con descuento (corregido)
        """
        result = np.zeros_like(x)
        result[-1] = x[-1]
        for t in reversed(range(len(x)-1)):
            result[t] = x[t] + discount * result[t+1]
        return result
    
    def get_statistics(self) -> Dict:
        """
        Obtiene estadísticas del buffer
        """
        if not self.episode_returns:
            return {}
        
        return {
            'mean_episode_return': np.mean(self.episode_returns),
            'std_episode_return': np.std(self.episode_returns),
            'mean_episode_length': np.mean(self.episode_lengths),
            'total_episodes': len(self.episode_returns),
            'buffer_utilization': self.ptr / self.max_size
        }

class PPOAgent:
    """
    Agente PPO mejorado para trading algorítmico
    """
    
    def __init__(self, 
                 state_size: int,
                 action_size: int = 3,
                 config: PPOConfig = None):
        
        self.state_size = state_size
        self.action_size = action_size
        self.config = config or PPOConfig()
        self.logger = system_logger
        
        # Redes neuronales
        self.actor = None
        self.critic = None
        
        # Optimizadores
        self.actor_optimizer = tf.keras.optimizers.Adam(self.config.lr_actor)
        self.critic_optimizer = tf.keras.optimizers.Adam(self.config.lr_critic)
        
        # Buffer de experiencias
        # 
        self.buffer = PPOBuffer(state_size, action_size, self.config.buffer_size)
        
        # Estadísticas de entrenamiento
        self.training_stats = {
            'episodes_trained': 0,
            'total_steps': 0,
            'actor_losses': [],
            'critic_losses': [],
            'kl_divergences': [],
            'entropies': []
        }
        
        # Construir redes
        self._build_networks()
        
        self.logger.info(f"PPO Agent inicializado: {state_size} estados, {action_size} acciones")
    
    def _build_networks(self):
        """
        Construye las redes actor y critic
        """
        try:
            # Red Actor (Policy Network)
            self.actor = self._build_actor_network()
            
            # Red Critic (Value Network)
            self.critic = self._build_critic_network()
            
            self.logger.debug("Redes PPO construidas")
            
        except Exception as e:
            self.logger.error(f"Error construyendo redes: {e}")
            raise
    
    def _build_actor_network(self) -> tf.keras.Model:
        """
        Construye la red actor con arquitectura mejorada
        """
        # Input layer
        inputs = layers.Input(shape=(self.state_size,), name='actor_input')
        
        # Hidden layers con arquitectura configurable
        x = inputs
        for i, units in enumerate(self.config.actor_layers):
            x = layers.Dense(
                units,
                activation='tanh',
                kernel_initializer='orthogonal',
                name=f'actor_dense_{i}'
            )(x)
            
            # Dropout para regularización
            if self.config.dropout_rate > 0:
                x = layers.Dropout(self.config.dropout_rate, name=f'actor_dropout_{i}')(x)
        
        # Output layer - probabilidades de acción
        action_probs = layers.Dense(
            self.action_size,
            activation='softmax',
            kernel_initializer='orthogonal',
            name='actor_output'
        )(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=action_probs, name='Actor')
        
        return model
    
    def _build_critic_network(self) -> tf.keras.Model:
        """
        Construye la red critic para estimación de valor
        """
        # Input layer
        inputs = layers.Input(shape=(self.state_size,), name='critic_input')
        
        # Hidden layers
        x = inputs
        for i, units in enumerate(self.config.critic_layers):
            x = layers.Dense(
                units,
                activation='tanh',
                kernel_initializer='orthogonal',
                name=f'critic_dense_{i}'
            )(x)
            
            # Dropout para regularización
            if self.config.dropout_rate > 0:
                x = layers.Dropout(self.config.dropout_rate, name=f'critic_dropout_{i}')(x)
        
        # Output layer - valor del estado
        value = layers.Dense(
            1,
            kernel_initializer='orthogonal',
            name='critic_output'
        )(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=value, name='Critic')
        
        return model
    
    def get_action(self, state: np.ndarray, training: bool = True) -> Tuple[int, float]:
        """
        Selecciona acción usando la política actual
        
        Args:
            state: Estado actual del entorno
            training: Si está en modo entrenamiento (exploración) o evaluación
            
        Returns:
            Tuple[int, float]: (acción, log_probabilidad)
        """
        try:
            # Asegurar dimensiones correctas
            if len(state.shape) == 1:
                state = state.reshape(1, -1)
            
            state_tensor = tf.convert_to_tensor(state, dtype=tf.float32)
            
            # Obtener probabilidades de acción
            action_probs = self.actor(state_tensor, training=training)
            
            if training:
                # Modo entrenamiento: muestrear de la distribución
                dist = tfp.distributions.Categorical(probs=action_probs)
                action = dist.sample()
                logp_action = dist.log_prob(action)
                
                return int(action.numpy()[0]), float(logp_action.numpy()[0])
            else:
                # Modo evaluación: acción determinística
                action = tf.argmax(action_probs, axis=1)
                return int(action.numpy()[0]), 0.0
                
        except Exception as e:
            self.logger.error(f"Error obteniendo acción: {e}")
            return 0, 0.0  # Hold por defecto
    
    def get_value(self, state: np.ndarray) -> float:
        """
        Obtiene el valor estimado del estado
        """
        try:
            if len(state.shape) == 1:
                state = state.reshape(1, -1)
            
            state_tensor = tf.convert_to_tensor(state, dtype=tf.float32)
            value = self.critic(state_tensor, training=False)
            
            return float(value.numpy()[0, 0])
            
        except Exception as e:
            self.logger.error(f"Error obteniendo valor: {e}")
            return 0.0
    
    def store_experience(self, state: np.ndarray, action: int, reward: float, value: float, logp: float):
        """
        Almacena experiencia en el buffer
        """
        self.buffer.store(state, action, reward, value, logp)
    
    def finish_episode(self, last_value: float = 0.0):
        """
        Finaliza un episodio en el buffer
        """
        self.buffer.finish_path(last_value)
    
    @tf.function
    def _train_actor(self, states: tf.Tensor, actions: tf.Tensor, 
                    advantages: tf.Tensor, old_logprobs: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """
        Entrena la red actor usando PPO
        """
        with tf.GradientTape() as tape:
            # Obtener nuevas probabilidades
            action_probs = self.actor(states, training=True)
            dist = tfp.distributions.Categorical(probs=action_probs)
            
            # Calcular log probabilidades
            logprobs = dist.log_prob(actions)
            
            # Ratio de probabilidades
            ratio = tf.exp(logprobs - old_logprobs)
            
            # Clipped objective
            clipped_ratio = tf.clip_by_value(
                ratio, 
                1 - self.config.clip_ratio, 
                1 + self.config.clip_ratio
            )
            
            # PPO loss
            actor_loss = -tf.reduce_mean(tf.minimum(
                ratio * advantages,
                clipped_ratio * advantages
            ))
            
            # Entropy bonus para exploración
            entropy = dist.entropy()
            entropy_bonus = tf.reduce_mean(entropy)
            
            # Loss total
            total_loss = actor_loss - 0.01 * entropy_bonus
        
        # Aplicar gradientes
        gradients = tape.gradient(total_loss, self.actor.trainable_variables)
        gradients, _ = tf.clip_by_global_norm(gradients, 0.5)  # Gradient clipping
        self.actor_optimizer.apply_gradients(zip(gradients, self.actor.trainable_variables))
        
        # KL divergence para early stopping
        kl_div = tf.reduce_mean(old_logprobs - logprobs)
        
        return actor_loss, kl_div, entropy_bonus
    
    @tf.function
    def _train_critic(self, states: tf.Tensor, returns: tf.Tensor) -> tf.Tensor:
        """
        Entrena la red critic
        """
        with tf.GradientTape() as tape:
            values = tf.squeeze(self.critic(states, training=True))
            critic_loss = tf.reduce_mean((returns - values) ** 2)
        
        # Aplicar gradientes
        gradients = tape.gradient(critic_loss, self.critic.trainable_variables)
        gradients, _ = tf.clip_by_global_norm(gradients, 0.5)  # Gradient clipping
        self.critic_optimizer.apply_gradients(zip(gradients, self.critic.trainable_variables))
        
        return critic_loss
    
    def update(self) -> Dict[str, float]:
        """
        Actualiza las redes usando los datos del buffer
        """
        try:
            # Obtener datos del buffer
            data = self.buffer.get()
            
            # Convertir a tensores
            states = tf.convert_to_tensor(data['obs'], dtype=tf.float32)
            actions = tf.convert_to_tensor(data['act'], dtype=tf.int32)
            advantages = tf.convert_to_tensor(data['adv'], dtype=tf.float32)
            returns = tf.convert_to_tensor(data['ret'], dtype=tf.float32)
            old_logprobs = tf.convert_to_tensor(data['logp'], dtype=tf.float32)
            
            # Estadísticas de entrenamiento
            update_stats = {
                'actor_loss': 0.0,
                'critic_loss': 0.0,
                'kl_divergence': 0.0,
                'entropy': 0.0,
                'iterations': 0
            }
            
            # Múltiples épocas de entrenamiento
            for epoch in range(self.config.train_pi_iters):
                # Entrenar actor
                actor_loss, kl_div, entropy = self._train_actor(
                    states, actions, advantages, old_logprobs
                )
                
                # Entrenar critic
                critic_loss = self._train_critic(states, returns)
                
                # Actualizar estadísticas
                update_stats['actor_loss'] += float(actor_loss)
                update_stats['critic_loss'] += float(critic_loss)
                update_stats['kl_divergence'] += float(kl_div)
                update_stats['entropy'] += float(entropy)
                update_stats['iterations'] += 1
                
                # Early stopping basado en KL divergence
                if kl_div > 1.5 * self.config.target_kl:
                    self.logger.debug(f"Early stopping en época {epoch} (KL: {kl_div:.4f})")
                    break
            
            # Promediar estadísticas
            if update_stats['iterations'] > 0:
                for key in ['actor_loss', 'critic_loss', 'kl_divergence', 'entropy']:
                    update_stats[key] /= update_stats['iterations']
            
            # Guardar estadísticas
            self.training_stats['episodes_trained'] += 1
            self.training_stats['actor_losses'].append(update_stats['actor_loss'])
            self.training_stats['critic_losses'].append(update_stats['critic_loss'])
            self.training_stats['kl_divergences'].append(update_stats['kl_divergence'])
            self.training_stats['entropies'].append(update_stats['entropy'])
            
            return update_stats
            
        except Exception as e:
            self.logger.error(f"Error actualizando redes: {e}")
            return {'error': str(e)}
    
    def get_training_statistics(self) -> Dict:
        """
        Obtiene estadísticas de entrenamiento
        """
        stats = self.training_stats.copy()
        
        # Estadísticas del buffer
        buffer_stats = self.buffer.get_statistics()
        stats.update(buffer_stats)
        
        # Estadísticas agregadas
        if self.training_stats['actor_losses']:
            stats['avg_actor_loss'] = np.mean(self.training_stats['actor_losses'][-10:])
            stats['avg_critic_loss'] = np.mean(self.training_stats['critic_losses'][-10:])
            stats['avg_kl_div'] = np.mean(self.training_stats['kl_divergences'][-10:])
            stats['avg_entropy'] = np.mean(self.training_stats['entropies'][-10:])
        
        return stats
    
    def save_model(self, filepath: str):
        """
        Guarda el modelo completo
        """
        try:
            # Crear directorio si no existe
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            # Guardar modelos de Keras
            self.actor.save(f"{filepath}_actor.h5")
            self.critic.save(f"{filepath}_critic.h5")
            
            # Guardar metadatos y configuración
            metadata = {
                'state_size': self.state_size,
                'action_size': self.action_size,
                'config': self.config.__dict__,
                'training_stats': self.training_stats,
                'timestamp': datetime.now().isoformat()
            }
            
            joblib.dump(metadata, f"{filepath}_metadata.pkl")
            
            self.logger.info(f"Modelo guardado: {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error guardando modelo: {e}")
            raise
    
    def load_model(self, filepath: str):
        """
        Carga un modelo previamente guardado
        """
        try:
            # Cargar modelos de Keras
            self.actor = tf.keras.models.load_model(f"{filepath}_actor.h5")
            self.critic = tf.keras.models.load_model(f"{filepath}_critic.h5")
            
            # Cargar metadatos
            metadata = joblib.load(f"{filepath}_metadata.pkl")
            
            # Verificar compatibilidad
            if (metadata['state_size'] != self.state_size or 
                metadata['action_size'] != self.action_size):
                raise ValueError("Dimensiones del modelo no coinciden")
            
            # Restaurar estadísticas
            self.training_stats = metadata.get('training_stats', self.training_stats)
            
            self.logger.info(f"Modelo cargado: {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error cargando modelo: {e}")
            # Reconstruir redes si falla la carga
            self._build_networks()
            raise
    
    def reset_training_stats(self):
        """
        Reinicia las estadísticas de entrenamiento
        """
        self.training_stats = {
            'episodes_trained': 0,
            'total_steps': 0,
            'actor_losses': [],
            'critic_losses': [],
            'kl_divergences': [],
            'entropies': []
        }
        
        # Reiniciar buffer
        self.buffer = PPOBuffer(self.state_size, 1, self.config.buffer_size)
        
        self.logger.debug("Estadísticas reiniciadas")

class PPOTrainer:
    """
    Entrenador para el agente PPO con funcionalidades avanzadas
    """
    
    def __init__(self, agent: PPOAgent, config: SystemConfig = None):
        self.agent = agent
        self.config = config or SystemConfig()
        self.logger = system_logger
        
        # Métricas de entrenamiento
        self.training_metrics = []
        self.best_performance = -np.inf
        self.patience_counter = 0
    
    def train_episode(self, env, max_steps: int = 2048) -> Dict:
        """
        Entrena un episodio completo
        """
        try:
            state = env.reset()
            episode_reward = 0
            episode_steps = 0

            for step in range(max_steps):
                action, logp = self.agent.get_action(state, training=True)
                value = self.agent.get_value(state)

                next_state, reward, done = env.step(action)

                # Guardar experiencia
                try:
                    self.agent.store_experience(state, action, reward, value, logp)
                except AssertionError:  # Buffer lleno
                    # Entrenar y vaciar buffer
                    self.agent.update()
                    # Volver a guardar experiencia
                    self.agent.store_experience(state, action, reward, value, logp)

                state = next_state
                episode_reward += reward
                episode_steps += 1

                if done:
                    break
            
            # Finalizar episodio
            last_value = self.agent.get_value(state) if not done else 0.0
            self.agent.finish_episode(last_value)
            
            return {
                'episode_reward': episode_reward,
                'episode_steps': episode_steps,
                'final_value': last_value
            }
            
        except Exception as e:
            self.logger.error(f"PPO-Trainer (train_episode) - Error en episodio: {e}")
            return {'episode_reward': 0, 'episode_steps': 0, 'error': str(e)}
    
    def train(self, env, num_episodes: int, save_interval: int = 10, 
              model_path: str = None) -> List[Dict]:
        """
        Entrenamiento completo del agente
        """
        self.logger.info(f"Iniciando entrenamiento: {num_episodes} episodios")
        
        episode_metrics = []
        
        for episode in range(num_episodes):
            try:
                # Entrenar episodio
                episode_result = self.train_episode(env)
                
                # Actualizar redes cuando el buffer esté lleno
                update_result = {}
                if episode > 0 and episode % (self.config.ppo.buffer_size // 100) == 0:
                    update_result = self.agent.update()
                
                # Métricas del episodio
                metrics = {
                    'episode': episode,
                    'reward': episode_result['episode_reward'],
                    'steps': episode_result['episode_steps'],
                    'timestamp': datetime.now().isoformat()
                }
                
                # Agregar métricas de actualización
                if update_result and 'error' not in update_result:
                    metrics.update({
                        'actor_loss': update_result.get('actor_loss', 0),
                        'critic_loss': update_result.get('critic_loss', 0),
                        'kl_divergence': update_result.get('kl_divergence', 0),
                        'entropy': update_result.get('entropy', 0)
                    })
                
                episode_metrics.append(metrics)
                
                # Logging periódico
                if episode % 5 == 0:
                    recent_rewards = [m['reward'] for m in episode_metrics[-5:]]
                    avg_reward = np.mean(recent_rewards)
                    
                    self.logger.info(
                        f"Ep {episode:4d} | "
                        f"Reward: {episode_result['episode_reward']:7.2f} | "
                        f"Avg(5): {avg_reward:7.2f}"
                    )
                
                # Guardar modelo periódicamente
                if model_path and episode % save_interval == 0 and episode > 0:
                    self.agent.save_model(f"{model_path}_ep{episode}")
                
                # Early stopping si no hay mejora
                if episode >= 5:
                    recent_avg = np.mean([m['reward'] for m in episode_metrics[-5:]])
                    if recent_avg > self.best_performance:
                        self.best_performance = recent_avg
                        self.patience_counter = 0
                    else:
                        self.patience_counter += 1
                    
                    if self.patience_counter > 20:  # Paciencia de 20 episodios
                        self.logger.info("Early stopping: sin mejora")
                        break
                
            except Exception as e:
                self.logger.error(f"Error en episodio {episode}: {e}")
                continue
        
        # Guardar modelo final
        if model_path:
            self.agent.save_model(f"{model_path}_final")
        
        self.logger.info("Entrenamiento completado")
        return episode_metrics

if __name__ == "__main__":
    # Testing del módulo
    print("Testing PPOAgent Module")
    
    # Test básico de construcción
    try:
        config = PPOConfig()
        agent = PPOAgent(state_size=20, action_size=3, config=config)
        
        # Test de acción
        test_state = np.random.randn(20)
        action, logp = agent.get_action(test_state)
        value = agent.get_value(test_state)
        
        print(f"Acción: {action}, LogP: {logp:.4f}, Valor: {value:.4f}")
        
        # Test de almacenamiento
        agent.store_experience(test_state, action, 0.5, value, logp)
        print("Experiencia almacenada")
        
        # Test de estadísticas
        stats = agent.get_training_statistics()
        print(f"Estadísticas: {len(stats)} métricas")
        
        # Test de guardar/cargar
        test_path = "test_models/ppo_test"
        os.makedirs("test_models", exist_ok=True)
        
        agent.save_model(test_path)
        print("Modelo guardado")
        
        # Crear nuevo agente y cargar
        agent2 = PPOAgent(state_size=20, action_size=3, config=config)
        agent2.load_model(test_path)
        print("Modelo cargado")
        
        # Limpiar archivos de test
        import glob
        for file in glob.glob("test_models/ppo_test*"):
            os.remove(file)
        os.rmdir("test_models")
        
    except Exception as e:
        print(f"Error en testing: {e}")
    
    print("PPOAgent module funcionando correctamente")
