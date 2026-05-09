import gradio as gr

js = """
(old_text) => {
    return new Promise((resolve) => {
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRecognition) { 
            alert("Speech Recognition not supported in this browser."); 
            resolve(old_text); 
            return; 
        }
        const recognition = new SpeechRecognition();
        recognition.onresult = (event) => {
            const transcript = event.results[0][0].transcript;
            resolve(old_text ? old_text + " " + transcript : transcript);
        };
        recognition.onerror = (event) => {
            console.error("Speech error:", event.error);
            resolve(old_text);
        };
        recognition.start();
    });
}
"""

with gr.Blocks() as demo:
    with gr.Row():
        txt = gr.Textbox(label="Text")
        btn = gr.Button("🎤")
    btn.click(None, inputs=[txt], outputs=[txt], js=js)

demo.launch(server_port=7862)
