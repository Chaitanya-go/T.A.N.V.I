import sys
import os

# Put src/ first so the local `tanvi` package always wins over any installed package
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from tanvi.agent.orchestrator import TanviOrchestrator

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
