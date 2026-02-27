import uvicorn
import webbrowser
from threading import Timer

def open_browser():
    webbrowser.open("http://localhost:8000")

if __name__ == "__main__":
    print("=" * 50)
    print("🚀 Starting Face Anti-Spoofing Server")
    print("📚 API Docs: http://localhost:8000/docs")
    print("🖥️  Web Interface: http://localhost:8000")
    print("=" * 50)
    
    # Open browser after 1.5 seconds
    Timer(1.5, open_browser).start()
    
    # Start server
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )