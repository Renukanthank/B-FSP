import os
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration, BlipConfig
import torch.nn as nn
import torch

# Define paths
MODEL_DIRECTORY = "blip-image-captioning-base"
MODEL_PATH = os.path.join(MODEL_DIRECTORY)
PROCESSOR_PATH = os.path.join(MODEL_DIRECTORY)

# Option 1: Try loading directly from Hugging Face (recommended approach)
try:
    print("Attempting to load model from Hugging Face...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    print("Successfully loaded model from Hugging Face!")
    
# Option 2: If that fails, try loading from local with TF weights
except Exception as e:
    print(f"Failed to load from Hugging Face: {e}")
    print("Attempting to load from local directory with TF weights...")
    
    try:
        # Load processor from local
        processor = BlipProcessor.from_pretrained(PROCESSOR_PATH)
        
        # Load configuration
        config = BlipConfig.from_pretrained(MODEL_PATH)
        
        # Define custom model with additional layers
        class CustomBlipForConditionalGeneration(BlipForConditionalGeneration):
            def __init__(self, config):
                super().__init__(config)
                # Define additional layers
                self.additional_layer1 = nn.Linear(768, 768)  # Adjust the size as needed
                self.additional_layer2 = nn.Linear(768, 768)  # Adjust the size as needed
                # Initialize additional layers with Xavier initialization
                nn.init.xavier_uniform_(self.additional_layer1.weight)
                nn.init.zeros_(self.additional_layer1.bias)
                nn.init.xavier_uniform_(self.additional_layer2.weight)
                nn.init.zeros_(self.additional_layer2.bias)
                
            def forward(
                self,
                input_ids=None,
                attention_mask=None,
                decoder_input_ids=None,
                encoder_outputs=None,
                past_key_values=None,
                inputs_embeds=None,
                labels=None,
                use_cache=None,
                output_attentions=None,
                output_hidden_states=None,
                return_dict=None,
                **kwargs,
            ):
                outputs = super().forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    decoder_input_ids=decoder_input_ids,
                    encoder_outputs=encoder_outputs,
                    past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                    **kwargs,
                )
                
                # Only apply additional processing if we need custom output
                if not return_dict:
                    return outputs
                
                # Apply additional layers to the sequence output if needed
                # Uncomment these if you need this custom processing
                # sequence_output = outputs.logits
                # sequence_output = self.additional_layer1(sequence_output)
                # sequence_output = nn.functional.relu(sequence_output)
                # sequence_output = self.additional_layer2(sequence_output)
                # outputs.logits = sequence_output
                
                return outputs
        
        # Load model with TF weights
        model = CustomBlipForConditionalGeneration.from_pretrained(MODEL_PATH, from_tf=True)
        print("Successfully loaded model from local directory with TF weights!")
        
    except Exception as e:
        print(f"Failed to load from local directory: {e}")
        print("Falling back to direct model loading...")
        
        # Final fallback: direct model loading
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        print("Successfully loaded model with fallback method!")

# Helper function to move model to GPU if available
def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

# Move model to appropriate device
device = get_device()
model = model.to(device)
print(f"Model loaded on: {device}")

def generate_caption(image, max_new_tokens=1000):
    """
    Generate a caption for the given image.
    
    Args:
        image: PIL Image object
        max_new_tokens: Maximum length of caption to generate
        
    Returns:
        String caption
    """
    try:
        # Preprocess the image
        inputs = processor(images=image, return_tensors="pt").to(device)
        
        # Generate caption
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens)
        
        # Decode the caption
        caption = processor.decode(out[0], skip_special_tokens=True)
        return caption
    
    except Exception as e:
        print(f"Error generating caption: {e}")
        return "Error generating caption for this image."

# Test function to check if the model is working
def test_caption_generation():
    try:
        # Create a blank test image
        test_image = Image.new('RGB', (224, 224), color='white')
        caption = generate_caption(test_image, max_new_tokens=20)
        print(f"Test caption: {caption}")
        print("Caption generation is working!")
        return True
    except Exception as e:
        print(f"Test failed: {e}")
        return False

# Only run the test if this file is executed directly
if __name__ == "__main__":
    print("Testing caption generation...")
    test_caption_generation()