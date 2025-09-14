# Clash Royale Bot 🏰⚔️

An AI-powered bot for Clash Royale using computer vision and reinforcement learning techniques.

## 🚀 Features

- **Computer Vision**: Real-time troop and card detection using YOLOv8
- **Reinforcement Learning**: DQN-based agent for strategic decision making
- **Game State Analysis**: Live battlefield monitoring and health detection
- **Automated Actions**: Smart card placement and battle management
- **Training Pipeline**: Complete RL training system with experience replay

## 🏗️ Architecture

### Core Components

- **`rl_trainer.py`** - Main RL training pipeline with DQN implementation
- **`game_state_master.py`** - Game state detection and battlefield analysis
- **`troop_detector.py`** - YOLOv8-based troop detection system
- **`card_master.py`** - Card recognition and hand management
- **`action_master.py`** - Action execution and click automation
- **`health_master.py`** - Health bar detection and tracking

### Detection Systems

- **Troop Detection**: Custom YOLOv8 model trained on Clash Royale gameplay
- **Card Recognition**: Template matching for card identification
- **Health Monitoring**: Computer vision-based health bar analysis
- **Battlefield Mapping**: Real-time coordinate system for troop positioning

## 🛠️ Setup

### Prerequisites

- Python 3.10+
- macOS (current implementation uses macOS-specific libraries)

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/dario-soatto/clash-royale-bot.git
   cd clash-royale-bot
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv clash_env
   source clash_env/bin/activate  # On macOS/Linux
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download pre-trained models** (if available):
   - Place YOLOv8 weights in the project directory
   - Ensure card templates are in `data/card_templates/`

## 🎮 Usage

### Training the RL Agent

```bash
python rl_trainer.py
```

### Testing Components

- **Troop Detection**: `python troop_detector.py`
- **Game State**: `python game_state_master.py`
- **Card Detection**: `python card_master.py`

### Quick Tests

```bash
python quick_test.py  # General functionality test
python test_troop_model.py  # YOLO model testing
```

## 🧠 How It Works

1. **Screen Capture**: Captures game screen in real-time
2. **Computer Vision**: Processes images to detect troops, cards, and game state
3. **State Representation**: Converts visual information into RL state vectors
4. **Decision Making**: DQN agent selects optimal actions based on current state
5. **Action Execution**: Translates decisions into precise mouse clicks and card placements

## 📊 Training Data

The system uses:
- Custom dataset of Clash Royale gameplay screenshots
- YOLOv8 annotations for troop detection
- Reward system based on game outcomes and strategic objectives

## ⚠️ Important Notes

- **Educational Purpose**: This project is for learning and research purposes
- **Terms of Service**: Please respect Clash Royale's terms of service
- **Performance**: Requires good hardware for real-time processing
- **Platform**: Currently optimized for macOS

## 🤝 Contributing

Feel free to contribute by:
- Improving detection accuracy
- Adding new card types
- Enhancing the RL algorithm
- Cross-platform compatibility

## 📝 License

This project is for educational purposes only. Please ensure compliance with game terms of service.

---

**Disclaimer**: This bot is created for educational and research purposes. Use responsibly and in accordance with game policies.
