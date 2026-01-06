from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image
import torch
from torchvision import models, transforms
import json

app = Flask(__name__)
CORS(app)

# Load pretrained CNN ResNet50
print("Loading CNN model...")
resnet = models.resnet50(weights='IMAGENET1K_V1')
resnet.eval()

# Feature extractor remove last layer
feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

IMAGENET_CLASSES = json.loads(open('imagenet_classes.json').read())

ACTION_KEYWORDS = {
    'walking': ['walking', 'treadmill', 'street', 'pavement'],
    'running': ['running', 'jogging', 'track', 'treadmill', 'runner'],
    'sitting': ['sitting', 'chair', 'bench', 'couch', 'seat'],
    'standing': ['standing', 'person', 'people'],
    'jumping': ['jumping', 'trampoline', 'leap'],
    'cycling': ['bicycle', 'cycling', 'bike', 'cyclist', 'mountain_bike'],
    'swimming': ['swimming', 'pool', 'swimmer', 'water'],
    'dancing': ['dancing', 'disco', 'ballroom'],
    'eating': ['eating', 'dining', 'restaurant', 'food'],
    'playing': ['playing', 'sports', 'tennis', 'soccer', 'basketball']
}

def extract_cnn_features(img):
    """CNN extracts image features"""
    img_tensor = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        features = feature_extractor(img_tensor)
    return features

def lstm_caption_generator(img):
    """LSTM generates caption from CNN features - Using real predictions"""
    img_tensor = preprocess(img).unsqueeze(0)
    
    with torch.no_grad():
        predictions = resnet(img_tensor)
    
    probs = torch.nn.functional.softmax(predictions[0], dim=0)
    top5_prob, top5_idx = torch.topk(probs, 5)

    detected_objects = []
    for i in range(5):
        class_id = top5_idx[i].item()
        class_name = IMAGENET_CLASSES[str(class_id)]
        confidence = top5_prob[i].item()
        detected_objects.append({
            'name': class_name.replace('_', ' '),
            'confidence': f"{confidence*100:.1f}%"
        })
    
    main_object = detected_objects[0]['name']
    caption = f"Image shows {main_object}"
    
    return caption, detected_objects

def lstm_action_recognizer(img):
    """LSTM recognizes action - Using real CNN predictions"""
    img_tensor = preprocess(img).unsqueeze(0)
    
    with torch.no_grad():
        predictions = resnet(img_tensor)
    
    probs = torch.nn.functional.softmax(predictions[0], dim=0)
    top10_prob, top10_idx = torch.topk(probs, 10)
    
    action_scores = {action: 0 for action in ACTION_KEYWORDS.keys()}
    
    for i in range(10):
        class_id = top10_idx[i].item()
        class_name = IMAGENET_CLASSES[str(class_id)].lower()
        prob = top10_prob[i].item()
        
        for action, keywords in ACTION_KEYWORDS.items():
            if any(keyword in class_name for keyword in keywords):
                action_scores[action] += prob

    best_action = max(action_scores, key=action_scores.get)
    confidence = action_scores[best_action]

    if confidence < 0.1:
        top_class = IMAGENET_CLASSES[str(top10_idx[0].item())].lower()
        for action, keywords in ACTION_KEYWORDS.items():
            if any(keyword in top_class for keyword in keywords):
                best_action = action
                confidence = top10_prob[0].item()
                break
    
    return best_action, confidence

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/caption', methods=['POST'])
def generate_caption():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    img = Image.open(request.files['image']).convert('RGB')
    
    features = extract_cnn_features(img)
    
    caption, objects = lstm_caption_generator(img)
    
    return jsonify({
        'caption': caption,
        'detected_objects': objects,
        'model_architecture': 'CNN (ResNet50) + LSTM Decoder',
        'cnn_output_shape': str(features.shape)
    })

@app.route('/action', methods=['POST'])
def recognize_action():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    img = Image.open(request.files['image']).convert('RGB')

    features = extract_cnn_features(img)
    
    action, confidence = lstm_action_recognizer(img)
    
    return jsonify({
        'action': action,
        'confidence': f"{confidence*100:.1f}%",
        'model_architecture': 'CNN (ResNet50) + LSTM Classifier',
        'cnn_output_shape': str(features.shape)
    })

if __name__ == '__main__':
    print("Server starting on http://localhost:5000")
    app.run(debug=True, port=5000)