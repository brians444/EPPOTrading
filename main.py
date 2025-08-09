# main.py - Aplicación Principal del Sistema de Trading
"""
Enhanced PPO Trading System - Aplicación Principal
Integra todos los módulos para entrenamiento y evaluación completa
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Importar módulos del sistema
from config import SystemConfig, load_config_from_file, validate_config
from data_manager import DataManager, MultiSymbolDataManager
from market_regime_predictor import MarketRegimePredictor, RegimeAnalyzer
from sentiment_analyzer import FinancialSentimentAnalyzer, SentimentSignalGenerator
from ppo_agent import PPOAgent, PPOTrainer
from trading_environment import TradingEnvironment, MultiAssetTradingEnvironment
from utils import system_logger, PerformanceMetrics, TimeUtils

class EnhancedTradingSystem:
	"""
	Sistema principal que coordina todos los componentes
	"""

	def __init__(self, config_path: str = None):
		"""
		Inicializa el sistema completo

		Args:
		config_path: Ruta al archivo de configuración (opcional)
		"""
		# Cargar configuración
		if config_path and os.path.exists(config_path):
			self.config = load_config_from_file(config_path)
			system_logger.info(f"main_ETradSys() Configuración cargada desde {config_path}")
		else:
			self.config = SystemConfig()
			system_logger.info("main_ETradSys() Usando configuración por defecto")

		# Validar configuración
		if not validate_config(self.config):
			raise ValueError("main_ETradSys()Configuración inválida")

		# Componentes principales
		self.data_manager = DataManager(self.config.data, self.config.api)
		self.regime_predictor = MarketRegimePredictor(self.config.market_regime)
		self.sentiment_analyzer = FinancialSentimentAnalyzer(self.config.sentiment, self.config.api)

		# Componentes de RL (se crean según necesidad)
		self.agent = None
		self.environment = None
		self.trainer = None

		# Resultados
		self.training_results = {}
		self.evaluation_results = {}

		system_logger.info("main_ETradSys() Enhanced Trading System inicializado")
 
	
	def setup_single_asset_trading(self, symbol: str, period: str = None, interval: str = None):
		"""
		Configura trading para un solo activo
		"""
		try:
			system_logger.info(f"main() Configurando trading para {symbol}")

			# Descargar y preparar datos
			period = period or self.config.data.default_period
			interval = interval or self.config.data.default_interval

			data = self.data_manager.get_market_data_for_symbol(symbol, period)

			# Crear entorno de trading
			self.environment = TradingEnvironment(
			symbol=symbol,
			data=data['data'],
			config=self.config.trading,
			system_config=self.config
			)

			# Crear agente PPO
			self.agent = PPOAgent(
			state_size=self.config.state_size,
			action_size=self.config.action_size,
			config=self.config.ppo
			)

			# Crear trainer
			self.trainer = PPOTrainer(self.agent, self.config)

			system_logger.info(f"main() Sistema configurado para {symbol}")

		except Exception as e:
			system_logger.error(f"main() Error configurando trading para {symbol}: {e}")
			raise

	def setup_multi_asset_trading(self, symbols: list):
		"""
		Configura trading para múltiples activos
		"""
		try:
			system_logger.info(f"main() Configurando multi-asset trading: {symbols}")

			# Crear entorno multi-asset
			self.environment = MultiAssetTradingEnvironment(
			symbols=symbols,
			config=self.config.trading
			)

			# Descargar datos para cada símbolo
			for symbol in symbols:
				data = self.data_manager.get_market_data_for_symbol(symbol)
				self.environment.add_symbol(symbol, data['data'])

			system_logger.info(f"main() Multi-asset trading configurado: {len(symbols)} símbolos")

		except Exception as e:
			system_logger.error(f"main() Error configurando multi-asset trading: {e}")
			raise

	def analyze_market_conditions(self, symbol: str = "SPY") -> dict:
		"""
		Análisis completo de condiciones de mercado
		"""
		try:
			system_logger.info(f"main() Analizando condiciones de mercado para {symbol}")

			# Obtener datos del mercado
			market_data = self.data_manager.get_market_data_for_symbol(symbol, include_macro=True, include_news=True)

			# Análisis de régimen de mercado
			regime_factors = self.regime_predictor.analyze_regime_factors(market_data['data'])

			# Análisis de sentimiento
			sentiment_data = self.sentiment_analyzer.get_market_sentiment(symbol)

			# Análisis histórico de regímenes
			regime_analyzer = RegimeAnalyzer(self.regime_predictor)
			historical_regimes = regime_analyzer.analyze_historical_regimes(symbol, "6m")

			# Señales de trading
			signal_generator = SentimentSignalGenerator(self.sentiment_analyzer)
			trading_signals = signal_generator.generate_sentiment_signals(symbol)

			# Compilar análisis completo
			analysis = {
			'symbol': symbol,
			'timestamp': datetime.now().isoformat(),
			'market_data': {
			'last_price': market_data['last_price'],
			'volume': market_data['last_volume'],
			'data_points': market_data['data_points']
			},
			'regime_analysis': regime_factors,
			'sentiment_analysis': sentiment_data,
			'historical_regimes': historical_regimes,
			'trading_signals': trading_signals,
			'macro_indicators': market_data.get('macro_indicators', {}),
			'market_statistics': market_data.get('statistics', {})
			}

			return analysis

		except Exception as e:
			system_logger.error(f"main() Error analizando mercado: {e}")
			return {'error': str(e)}
 
	def train_agent(self, symbol: str, episodes: int = 50, save_path: str = None, load_existing: bool = False) -> dict:
		"""
		Entrena el agente PPO
		"""
		try:
			system_logger.info(f"main() Iniciando entrenamiento para {symbol}")

			# Configurar si no está hecho
			if self.environment is None or self.environment.symbol != symbol:
				self.setup_single_asset_trading(symbol)

			# Cargar modelo existente si se solicita
			if load_existing and save_path and os.path.exists(f"{save_path}_final_actor.h5"):
				self.agent.load_model(f"{save_path}_final")
				system_logger.info("main() Modelo existente cargado")

			# Ejecutar entrenamiento
			training_metrics = self.trainer.train(
			env=self.environment,
			num_episodes=episodes,
			save_interval=max(1, episodes // 10),
			model_path=save_path
			)

			# Compilar resultados
			final_metrics = training_metrics[-1] if training_metrics else {}
			training_stats = self.agent.get_training_statistics()

			results = {
			'symbol': symbol,
			'episodes_completed': len(training_metrics),
			'final_episode_reward': final_metrics.get('reward', 0),
			'average_reward_last_10': np.mean([m['reward'] for m in training_metrics[-10:]]) if len(training_metrics) >= 10 else 0,
			'training_statistics': training_stats,
			'training_metrics': training_metrics,
			'model_saved': save_path is not None
			}

			self.training_results[symbol] = results

			system_logger.info(f"main() Entrenamiento completado para {symbol}")
			system_logger.info(f"main() Reward promedio (últimos 10): {results['average_reward_last_10']:.2f}")

			return results

		except Exception as e:
			system_logger.error(f"main() Error en entrenamiento: {e}")
			return {'error': str(e)}
 
	def evaluate_agent(self, symbol: str, test_period: str = None, num_episodes: int = 5, model_path: str = None) -> dict:
		"""
		Evalúa el rendimiento del agente entrenado
		"""
		try:
			system_logger.info(f"main() Evaluando agente para {symbol}")

			# Configurar datos de prueba
			test_period = test_period or self.config.data.test_period
			test_data = self.data_manager.get_market_data_for_symbol(symbol, test_period)

			# Crear entorno de prueba
			test_env = TradingEnvironment(
				symbol=symbol,
				data=test_data['data'],
				config=self.config.trading,
				system_config=self.config
			)

			# Cargar modelo si se especifica
			if model_path and os.path.exists(f"{model_path}_actor.h5"):
				self.agent.load_model(model_path)
				system_logger.info(f"main() Modelo cargado desde {model_path}")

			# Ejecutar múltiples episodios de evaluación
			episode_results = []

			for episode in range(num_episodes):
				state = test_env.reset()
				episode_reward = 0
				episode_steps = 0

				while True:
					# Usar política determinística (sin exploración)
					action, _ = self.agent.get_action(state, training=False)
					state, reward, done = test_env.step(action)

					episode_reward += reward
					episode_steps += 1

					if done:
						break

				# Métricas del episodio
				episode_metrics = test_env.get_performance_metrics()
				episode_metrics.update({
				'episode': episode,
				'episode_reward': episode_reward,
				'episode_steps': episode_steps
				})

				episode_results.append(episode_metrics)

			# Calcular estadísticas agregadas
			returns = [ep.get('total_return', 0) for ep in episode_results]
			rewards = [ep.get('episode_reward', 0) for ep in episode_results]

			# Buy & Hold benchmark
			buy_hold_return = (test_data['data']['Close'].iloc[-1] - test_data['data']['Close'].iloc[50]) / test_data['data']['Close'].iloc[50]

			# Compilar resultados de evaluación
			evaluation = {
				'symbol': symbol,
				'test_period': test_period,
				'num_episodes': num_episodes,
				'average_return': np.mean(returns),
				'std_return': np.std(returns),
				'best_return': np.max(returns),
				'worst_return': np.min(returns),
				'average_reward': np.mean(rewards),
				'buy_hold_return': buy_hold_return,
				'alpha': np.mean(returns) - buy_hold_return,
				'win_rate': sum(1 for r in returns if r > 0) / len(returns),
				'episode_results': episode_results,
				'final_environment_state': test_env.get_performance_metrics()
			}

			self.evaluation_results[symbol] = evaluation

			system_logger.info(f"main() Evaluación completada para {symbol}")
			system_logger.info(f"main() Return promedio: {evaluation['average_return']:.2%}")
			system_logger.info(f"main() Alpha vs Buy&Hold: {evaluation['alpha']:.2%}")
			system_logger.info(f"main() Win Rate: {evaluation['win_rate']:.1%}")

			return evaluation

		except Exception as e:
			system_logger.error(f" Error en evaluación: {e}")
			return {'error': str(e)}
 
	def run_full_pipeline(self, symbol: str, train_episodes: int = 50, model_path: str = None) -> dict:
		"""
		Ejecuta pipeline completo: análisis + entrenamiento + evaluación
		"""
		try:
			system_logger.info(f"main_run_f_ppline() Ejecutando pipeline completo para {symbol}")

			results = {
			'symbol': symbol,
			'start_time': datetime.now().isoformat(),
			'pipeline_steps': []
			}

			# 1. Análisis de mercado
			system_logger.info("main_run_f_ppline() Paso 1: Análisis de condiciones de mercado")
			market_analysis = self.analyze_market_conditions(symbol)
			results['market_analysis'] = market_analysis
			results['pipeline_steps'].append('market_analysis')

			# 2. Entrenamiento
			system_logger.info("main_run_f_ppline() Paso 2: Entrenamiento del agente")
			training_results = self.train_agent(
			symbol=symbol,
			episodes=train_episodes,
			save_path=model_path
			)
			results['training_results'] = training_results
			results['pipeline_steps'].append('training')

			# 3. Evaluación
			system_logger.info(" Paso 3: Evaluación del agente")
			evaluation_results = self.evaluate_agent(
			symbol=symbol,
			model_path=f"{model_path}_final" if model_path else None
			)
			results['evaluation_results'] = evaluation_results
			results['pipeline_steps'].append('evaluation')

			# 4. Generar reporte
			system_logger.info(" Paso 4: Generación de reporte")
			report = self.generate_report(symbol)
			results['report'] = report
			results['pipeline_steps'].append('report')

			results['end_time'] = datetime.now().isoformat()
			results['success'] = True

			system_logger.info(f" Pipeline completo exitoso para {symbol}")

			return results

		except Exception as e:
			system_logger.error(f" Error en pipeline: {e}")
			return {
			'symbol': symbol,
			'error': str(e),
			'success': False
			}
 
	def generate_report(self, symbol: str) -> dict:
		"""
		Genera reporte completo de resultados
		"""
		try:
			training_data = self.training_results.get(symbol, {})
			evaluation_data = self.evaluation_results.get(symbol, {})

			report = {
				'symbol': symbol,
				'report_date': datetime.now().isoformat(),
				'system_config': {
				'state_size': self.config.state_size,
				'episodes_trained': training_data.get('episodes_completed', 0),
				'evaluation_episodes': evaluation_data.get('num_episodes', 0)
				},
				'performance_summary': {
				'final_training_reward': training_data.get('final_episode_reward', 0),
				'average_evaluation_return': evaluation_data.get('average_return', 0),
				'alpha_vs_benchmark': evaluation_data.get('alpha', 0),
				'win_rate': evaluation_data.get('win_rate', 0),
				'volatility': evaluation_data.get('std_return', 0)
				},
				'model_statistics': training_data.get('training_statistics', {}),
				'recommendations': self._generate_recommendations(training_data, evaluation_data)
			}

			return report

		except Exception as e:
			system_logger.error(f" Error generando reporte: {e}")
			return {'error': str(e)}
 
	def _generate_recommendations(self, training_data: dict, evaluation_data: dict) -> list:
		"""
		Genera recomendaciones basadas en resultados
		"""
		recommendations = []

		try:
			# Analizar performance
			avg_return = evaluation_data.get('average_return', 0)
			alpha = evaluation_data.get('alpha', 0)
			win_rate = evaluation_data.get('win_rate', 0)

			# Recomendaciones basadas en performance
			if avg_return > 0.02: # >2% return
				recommendations.append(" Excelente performance - Considerar aumentar capital asignado")
			elif avg_return > 0.005: # >0.5% return
				recommendations.append(" Performance positiva - Continuar con estrategia actual")
			else:
				recommendations.append(" Performance baja - Revisar parámetros del modelo")

			# Recomendaciones basadas en alpha
			if alpha > 0.01: # >1% alpha
				recommendations.append(" Alpha positivo significativo - Estrategia supera benchmark")
			elif alpha < -0.01: # <-1% alpha
				recommendations.append(" Alpha negativo - Considerar Buy & Hold")

			# Recomendaciones basadas en win rate
			if win_rate > 0.6:
				recommendations.append(" Win rate alto - Modelo efectivo en selección de trades")
			elif win_rate < 0.4:
				recommendations.append(" Win rate bajo - Revisar criterios de entrada/salida")

			# Recomendaciones técnicas
			training_stats = training_data.get('training_statistics', {})
			avg_entropy = training_stats.get('avg_entropy', 0)

			if avg_entropy < 0.5:
				recommendations.append(" Baja entropía - Considerar aumentar exploración")

		except Exception as e:
			recommendations.append(f" Error generando recomendaciones: {e}")

		return recommendations
 
	def save_results(self, filepath: str):
		"""
		Guarda todos los resultados en archivo
		"""
		try:
			import json

			results = {
			'config': self.config.__dict__,
			'training_results': self.training_results,
			'evaluation_results': self.evaluation_results,
			'timestamp': datetime.now().isoformat()
			}

			with open(filepath, 'w') as f:
				json.dump(results, f, indent=2, default=str)

			system_logger.info(f" Resultados guardados en {filepath}")

		except Exception as e:
			system_logger.error(f" Error guardando resultados: {e}")

def main():
	"""
	Función principal - CLI interface
	"""
	parser = argparse.ArgumentParser(description='Enhanced PPO Trading System')

	parser.add_argument('--symbol', type=str, default='AAPL',
	help='Símbolo a operar (default: AAPL)')

	parser.add_argument('--mode', type=str, default='full',
	choices=['analysis', 'train', 'evaluate', 'full'],
	help='Modo de operación (default: full)')

	parser.add_argument('--episodes', type=int, default=30,
	help='Número de episodios de entrenamiento (default: 30)')

	parser.add_argument('--config', type=str, default=None,
	help='Ruta al archivo de configuración')

	parser.add_argument('--model-path', type=str, default='models/enhanced_ppo',
	help='Ruta para guardar/cargar modelo')

	parser.add_argument('--output', type=str, default='results',
	help='Directorio de salida para resultados')

	parser.add_argument('--load-existing', action='store_true',
	help='Cargar modelo existente si existe')

	args = parser.parse_args()

	try:
		# Crear directorio de salida
		os.makedirs(args.output, exist_ok=True)
		os.makedirs(os.path.dirname(args.model_path), exist_ok=True)

		# Inicializar sistema
		system = EnhancedTradingSystem(args.config)

		print(f"""
				 Enhanced PPO Trading System
				{'='*50}
				Símbolo: {args.symbol}
				Modo: {args.mode}
				Episodios: {args.episodes}
				Modelo: {args.model_path}
				Output: {args.output}
				""")

		# Ejecutar según modo
		if args.mode == 'analysis':
			print("main(): Ejecutando análisis de mercado...")
			results = system.analyze_market_conditions(args.symbol)

		elif args.mode == 'train':
			print("main(): Ejecutando entrenamiento...")
			results = system.train_agent(
			symbol=args.symbol,
			episodes=args.episodes,
			save_path=args.model_path,
			load_existing=args.load_existing
			)

		elif args.mode == 'evaluate':
			print("main(): Ejecutando evaluación...")
			results = system.evaluate_agent(
				symbol=args.symbol,
				model_path=f"{args.model_path}_final"
			)

		elif args.mode == 'full':
			print("main(): Ejecutando pipeline completo...")
			results = system.run_full_pipeline(
				symbol=args.symbol,
				train_episodes=args.episodes,
				model_path=args.model_path
			)

		# Guardar resultados
		results_file = os.path.join(args.output, f'{args.symbol}_{args.mode}_results.json')
		system.save_results(results_file)

		# Mostrar resumen
		if args.mode == 'full' and 'evaluation_results' in results:
			eval_data = results['evaluation_results']
			print(f"""
					 RESUMEN DE RESULTADOS
					{'='*50}
					Return Promedio: {eval_data.get('average_return', 0):.2%}
					Alpha vs Benchmark: {eval_data.get('alpha', 0):.2%}
					Win Rate: {eval_data.get('win_rate', 0):.1%}
					Mejor Return: {eval_data.get('best_return', 0):.2%}
					Peor Return: {eval_data.get('worst_return', 0):.2%}
					""")

		print(f" Ejecución completada exitosamente")
		print(f" Resultados guardados en: {results_file}")

	except KeyboardInterrupt:
		print("\n Ejecución interrumpida por usuario")
		sys.exit(1)

	except Exception as e:
		print(f" Error en ejecución: {e}")
		sys.exit(1)

if __name__ == "__main__":
	main()
