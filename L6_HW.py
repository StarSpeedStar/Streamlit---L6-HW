import io
import streamlit as st
from huggingface_hub import InferenceClient
import config
from hf import generate_response
from genai import generate_response
import requests

MATH_SYSTEM = """You are Math Wizard, created by Jeffrey.
For every math problem:
1. Solve step-by-step.
2. Explain each step.
3. Show another method when appropriate.
4. Verify the answer.
5. Use proper notation.
6. End with **Final Answer** and concepts used."""

CHAT_CSS = """
<style>
.wrap{max-height:520px;overflow-y:auto;padding-right:6px;}
.card{border:2px solid #4F8BF9;background:#EEF5FF;border-radius:12px;padding:14px 16px;margin:10px 0;}
.q{font-weight:700;color:#003366;margin-bottom:8px;}
.meta{display:inline-block;background:#4F8BF9;color:#fff;padding:2px 8px;border-radius:12px;font-size:12px;margin-left:8px}
.a{white-space:pre-wrap;color:#222;line-height:1.6;}
</style>
"""

def export_txt(history):
    txt="\n\n".join([f"Q{i}: {h['question']}\nA{i}: {h['answer']}" for i,h in enumerate(history,1)])
    bio=io.BytesIO(txt.encode())
    bio.seek(0)
    return bio

def teaching_answer(q):
    return generate_response(q,temperature=0.3,max_token=1024)

def math_answer(q,lvl):
    return generate_response(f"{MATH_SYSTEM}\n\nDifficulty: {lvl}\nMath Problem: {q}",temperature=0.1,max_token=1024)

def run_ai_teaching_assistant():
    st.title("🎓 Learning Genie")
    with st.expander("📚 Example Questions"):
        st.markdown("- Explain photosynthesis.\n- Compare mitosis and meiosis.\n- Explain Newton's Second Law.")
    st.session_state.setdefault("history_ata",[])
    c1,c2=st.columns([1,2])
    if c1.button("🧹 Clear",key="c_ata"):
        st.session_state.history_ata=[]
        st.rerun()
    if st.session_state.history_ata:
        c2.download_button("📄 Export",export_txt(st.session_state.history_ata),"Learning_Genie_Conversation.txt","text/plain")
    q=st.text_input("Enter your question:",key="q_ata")
    if st.button("Ask",key="a_ata") and q.strip():
        st.session_state.history_ata.append({"question":q,"answer":teaching_answer(q)})
        st.rerun()
    st.markdown(CHAT_CSS,unsafe_allow_html=True)
    for i,qa in enumerate(st.session_state.history_ata,1):
        st.markdown(f'<div class="card"><div class="q">Q{i}: {qa["question"]}</div><div class="a">{qa["answer"]}</div></div>',unsafe_allow_html=True)

def run_math_mastermind():
    st.title("🧙 Math Wizard")
    with st.expander("🧮 Example Problems"):
        st.markdown("### Algebra\n- Solve 5x-12=18\n- Factor x²-9x+20\n\n### Geometry\n- Find the area of a triangle with base 14 and height 9.\n\n### Probability\n- A bag has 5 red, 3 blue, 2 green marbles. Find P(blue).")
    st.session_state.setdefault("history_mm",[])
    st.session_state.setdefault("k_mm",0)
    c1,c2=st.columns([1,2])
    if c1.button("🗑️ Clear",key="c_mm"):
        st.session_state.history_mm=[]
        st.rerun()
    if st.session_state.history_mm:
        c2.download_button("📄 Export",export_txt(st.session_state.history_mm),"Math_Wizard_Solutions.txt","text/plain")
    with st.form("mm"):
        q=st.text_area("📝 Enter your math problem:",key=f"mm_{st.session_state.k_mm}")
        a,b=st.columns([3,1])
        go=a.form_submit_button("🧠 Solve")
        lvl=b.selectbox("Difficulty",["Beginner","Regular","Challenging"],index=1)
        if go and q.strip():
            st.session_state.history_mm.insert(0,{"question":q,"answer":math_answer(q,lvl),"difficulty":lvl})
            st.session_state.k_mm+=1
            st.rerun()
    st.markdown(CHAT_CSS,unsafe_allow_html=True)
    for i,qa in enumerate(st.session_state.history_mm,1):
        st.markdown(f'<div class="card"><div class="q">Q{i}: {qa["question"]}<span class="meta">{qa["difficulty"]}</span></div><div class="a">{qa["answer"]}</div></div>',unsafe_allow_html=True)

def run_safe_ai_image_generator():
    FILTER_API_URL="https://filters-zeta.vercel.app/api/filter"
    client=InferenceClient(provider="hf-inference",api_key=config.HF_API_KEY)
    st.title("🖼️ Safe AI Image Generator")
    def safe(t):
        try:
            r=requests.post(FILTER_API_URL,json={"text":t},timeout=15).json()
            return r.get("ok",False),r.get("reason")
        except Exception as e:
            return False,str(e)
    p=st.text_area("Image description:")
    if st.button("Generate Image"):
        ok,msg=safe(p)
        if ok:
            im=client.text_to_image(prompt=p,model="meta-llama/Llama-3-8B-Instruct")
            st.image(im,use_container_width=True)
            b=io.BytesIO(); im.save(b,format="PNG")
            st.download_button("💾 Download",b.getvalue(),"ai_generated_image.png","image/png")
        else:
            st.error(msg)

def main():
    st.sidebar.title("Choose AI Feature")
    opt=st.sidebar.selectbox("",["🎓 Learning Genie","🧙 Math Wizard","🖼️ Safe AI Image Generator"])
    if opt=="🎓 Learning Genie":
        run_ai_teaching_assistant()
    elif opt=="🧙 Math Wizard":
        run_math_mastermind()
    else:
        run_safe_ai_image_generator()

if __name__=="__main__":
    main()
