import os
from app import create_app
from app.config import Config

app = create_app(Config, load_models=True)

if __name__ == "__main__":
    print(f"Starting RetinalResNet-MA server at http://{Config.HOST}:{Config.PORT}")
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
