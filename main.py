import sys
import os

# Ensure Python can find all our modules from the root directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.orchestrator import TanviOrchestrator

if __name__ == "__main__":
    print(r"""
  _______    _      _   _  __      __  _____ 
 |__   __|  / \    | \ | | \ \    / / |_   _|
    | |    / _ \   |  \| |  \ \  / /    | |  
    | |   / ___ \  | . ` |   \ \/ /     | |  
    |_|  /_/   \_\ |_|\__|    \__/     |_|   
                                             
    Technological Autonomous Neural Virtual Intelligence
    """)
    
    try:
        bot = TanviOrchestrator()
        bot.run()
    except KeyboardInterrupt:
        print("\nGoodbye!")
