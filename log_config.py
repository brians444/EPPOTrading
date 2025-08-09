# log_config.py - Configuración de Logging

import logging
import sys

# Niveles de log por módulo
LOG_LEVELS = {
    'trading_system': logging.INFO,
    'data_manager': logging.WARNING,
    'market_regime_predictor': logging.WARNING,
    'sentiment_analyzer': logging.WARNING,
    'ppo_agent': logging.INFO,
    'trading_environment': logging.INFO,
    'main': logging.INFO,
    'utils': logging.WARNING
}

def configure_logging(verbose=False):
    '''Configurar logging para todo el sistema'''
    
    # Nivel base
    base_level = logging.DEBUG if verbose else logging.INFO
    
    # Desactivar logs de librerías externas
    logging.getLogger('tensorflow').setLevel(logging.ERROR)
    logging.getLogger('urllib3').setLevel(logging.ERROR)
    logging.getLogger('yfinance').setLevel(logging.ERROR)
    logging.getLogger('transformers').setLevel(logging.ERROR)
    logging.getLogger('openai').setLevel(logging.ERROR)
    
    # Configurar formato
    if verbose:
        format_str = '%(asctime)s [%(name)s] %(levelname)s: %(message)s'
    else:
        format_str = '[%(levelname)s] %(message)s'
    
    logging.basicConfig(
        level=base_level,
        format=format_str,
        datefmt='%H:%M:%S',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    
    # Aplicar niveles específicos
    for module, level in LOG_LEVELS.items():
        logging.getLogger(module).setLevel(level)
