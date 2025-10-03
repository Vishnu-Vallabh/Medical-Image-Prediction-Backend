from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import io
import base64
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Global variables for model
model = None
processor = None
device = None

def load_model():
    """Load the BLIP model for image captioning"""
    global model, processor, device
    
    try:
        print("Loading BLIP model (lightweight)...")
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        print(f"Using device: {device}")
        
        # Load BLIP model (smaller and faster than BiomedCLIP)
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        
        model.to(device)
        model.eval()
        print("BLIP model loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def generate_medical_response(image_description, question, language='en'):
    """Generate medical response based on image description and question"""
    
    # Simple rule-based medical responses in multiple languages
    responses = {
        'en': {
            'normal': "Based on the image analysis, this appears to be a normal medical image. However, please consult with a medical professional for proper diagnosis.",
            'abnormal': "The image shows some features that may require medical attention. Please consult with a healthcare provider for proper evaluation.",
            'unclear': "The image quality or content makes it difficult to provide a clear assessment. Consider retaking the image or consulting a medical professional.",
            'default': f"Image analysis shows: {image_description}. For medical questions, please consult with a qualified healthcare provider as AI analysis should not replace professional medical diagnosis."
        },
        'es': {
            'normal': "Basado en el análisis de imagen, esto parece ser una imagen médica normal. Sin embargo, consulte con un profesional médico para un diagnóstico adecuado.",
            'abnormal': "La imagen muestra algunas características que pueden requerir atención médica. Consulte con un proveedor de atención médica para una evaluación adecuada.",
            'unclear': "La calidad o contenido de la imagen hace difícil proporcionar una evaluación clara. Considere volver a tomar la imagen o consultar a un profesional médico.",
            'default': f"El análisis de imagen muestra: {image_description}. Para preguntas médicas, consulte con un proveedor de atención médica calificado ya que el análisis de IA no debe reemplazar el diagnóstico médico profesional."
        },
        'fr': {
            'normal': "Basé sur l'analyse d'image, cela semble être une image médicale normale. Cependant, veuillez consulter un professionnel médical pour un diagnostic approprié.",
            'abnormal': "L'image montre certaines caractéristiques qui peuvent nécessiter une attention médicale. Veuillez consulter un fournisseur de soins de santé pour une évaluation appropriée.",
            'unclear': "La qualité ou le contenu de l'image rend difficile de fournir une évaluation claire. Considérez reprendre l'image ou consulter un professionnel médical.",
            'default': f"L'analyse d'image montre: {image_description}. Pour les questions médicales, veuillez consulter un fournisseur de soins de santé qualifié car l'analyse IA ne doit pas remplacer le diagnostic médical professionnel."
        },
        'de': {
            'normal': "Basierend auf der Bildanalyse scheint dies ein normales medizinisches Bild zu sein. Bitte konsultieren Sie jedoch einen Arzt für eine ordnungsgemäße Diagnose.",
            'abnormal': "Das Bild zeigt einige Merkmale, die medizinische Aufmerksamkeit erfordern könnten. Bitte konsultieren Sie einen Gesundheitsdienstleister für eine ordnungsgemäße Bewertung.",
            'unclear': "Die Bildqualität oder der Inhalt macht es schwierig, eine klare Bewertung zu geben. Erwägen Sie, das Bild erneut aufzunehmen oder einen Arzt zu konsultieren.",
            'default': f"Bildanalyse zeigt: {image_description}. Für medizinische Fragen konsultieren Sie bitte einen qualifizierten Gesundheitsdienstleister, da KI-Analyse keine professionelle medizinische Diagnose ersetzen sollte."
        }
    }
    
    # Get language responses (default to English)
    lang_responses = responses.get(language, responses['en'])
    
    # Simple keyword-based classification
    description_lower = image_description.lower()
    question_lower = question.lower()
    
    if any(word in description_lower for word in ['normal', 'clear', 'healthy']):
        return lang_responses['normal']
    elif any(word in description_lower for word in ['abnormal', 'unusual', 'concerning']):
        return lang_responses['abnormal']
    elif any(word in description_lower for word in ['unclear', 'blurry', 'dark']):
        return lang_responses['unclear']
    else:
        return lang_responses['default']

def analyze_image(image_data, question, language='en'):
    """Analyze image using BLIP model"""
    if model is None:
        if not load_model():
            return {
                'error': 'Model not loaded',
                'confidence': 0,
                'answer': 'AI model is not available. Please try again later.'
            }
    
    try:
        # Convert image data to PIL Image
        image = Image.open(io.BytesIO(image_data))
        
        # Resize if too large (for faster processing)
        if image.size[0] > 512 or image.size[1] > 512:
            image.thumbnail((512, 512))
        
        # Generate image caption
        inputs = processor(image, return_tensors="pt").to(device)
        
        with torch.no_grad():
            out = model.generate(**inputs, max_length=50)
            caption = processor.decode(out[0], skip_special_tokens=True)
        
        # Generate medical response
        medical_response = generate_medical_response(caption, question, language)
        
        # Estimate confidence (simple heuristic)
        confidence = 0.7 if len(caption) > 10 else 0.5
        
        return {
            'answer': medical_response,
            'confidence': confidence,
            'model': 'BLIP + Medical Rules',
            'question': question,
            'language': language,
            'raw_caption': caption
        }
        
    except Exception as e:
        return {
            'error': str(e),
            'confidence': 0,
            'answer': 'An error occurred during image analysis. Please try again.'
        }

@app.route('/health')
def health():
    """Health check endpoint"""
    model_status = "loaded" if model is not None else "not loaded"
    return jsonify({
        'status': 'healthy',
        'model_status': model_status,
        'model': 'BLIP + Medical Rules',
        'device': str(device) if device else 'unknown'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image prediction"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        question = request.form.get('question', 'What do you see in this medical image?')
        language = request.form.get('language', 'en')
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            # Read image data
            image_data = file.read()
            
            # Analyze with BLIP model
            result = analyze_image(image_data, question, language)
            
            if 'error' in result:
                return jsonify(result), 500
            
            return jsonify({
                'success': True,
                'answer': result['answer'],
                'confidence': result['confidence'],
                'question': result['question'],
                'model': result['model'],
                'language': result['language']
            })
        else:
            return jsonify({'error': 'Invalid file type. Please upload an image.'}), 400
            
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500

def allowed_file(filename):
    """Check if file type is allowed"""
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

if __name__ == '__main__':
    print("Starting Medical AI Backend...")
    load_model()  # Load model on startup
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)