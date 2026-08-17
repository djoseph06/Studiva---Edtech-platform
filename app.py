from flask import Flask, render_template, request, session, redirect, url_for
from dotenv import load_dotenv
from google import genai
from google.genai import types

import pymupdf
import sqlite3
import os
from datetime import datetime


load_dotenv()

app = Flask(__name__)

app.secret_key = os.getenv(
    "FLASK_SECRET_KEY",
    "studiva-development-secret"
)

client = genai.Client()

DB_PATH = "studiva.db"


# -------------------------
# DATABASE
# -------------------------

def get_db():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    connection = get_db()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (conversation_id)
                REFERENCES conversations(id)
        )
    """)

    connection.commit()
    connection.close()


def create_conversation(title="New Study Session"):
    connection = get_db()

    cursor = connection.execute(
        """
        INSERT INTO conversations (
            title,
            created_at
        )
        VALUES (?, ?)
        """,
        (
            title,
            datetime.now().isoformat()
        )
    )

    conversation_id = cursor.lastrowid

    connection.commit()
    connection.close()

    return conversation_id


def save_message(conversation_id, role, content):
    connection = get_db()

    connection.execute(
        """
        INSERT INTO messages (
            conversation_id,
            role,
            content,
            created_at
        )
        VALUES (?, ?, ?, ?)
        """,
        (
            conversation_id,
            role,
            content,
            datetime.now().isoformat()
        )
    )

    connection.commit()
    connection.close()


def load_messages(conversation_id):
    connection = get_db()

    rows = connection.execute(
        """
        SELECT role, content
        FROM messages
        WHERE conversation_id = ?
        ORDER BY id ASC
        """,
        (conversation_id,)
    ).fetchall()

    connection.close()

    return [
        {
            "role": row["role"],
            "content": row["content"]
        }
        for row in rows
    ]


def load_conversations():
    connection = get_db()

    rows = connection.execute(
        """
        SELECT id, title, created_at
        FROM conversations
        ORDER BY id DESC
        """
    ).fetchall()

    connection.close()

    return rows


def rename_conversation(conversation_id, title):
    clean_title = title.strip()

    if len(clean_title) > 35:
        clean_title = clean_title[:35] + "..."

    connection = get_db()

    connection.execute(
        """
        UPDATE conversations
        SET title = ?
        WHERE id = ?
        """,
        (
            clean_title,
            conversation_id
        )
    )

    connection.commit()
    connection.close()


def get_conversation_title(conversation_id):
    connection = get_db()

    row = connection.execute(
        """
        SELECT title
        FROM conversations
        WHERE id = ?
        """,
        (conversation_id,)
    ).fetchone()

    connection.close()

    if row:
        return row["title"]

    return None


init_db()


# -------------------------
# CHAT CONTEXT
# -------------------------

def format_chat_history(messages, limit=8):
    recent_messages = []

    for message in messages[-limit:]:
        if message["role"] in ("user", "assistant"):
            recent_messages.append(
                f'{message["role"].upper()}: {message["content"]}'
            )

    return "\n\n".join(recent_messages)


# -------------------------
# GEMINI
# -------------------------

def ask_general(question, messages):
    history = format_chat_history(messages)

    prompt = f"""
You are Studiva, an AI study tutor.

Have a natural ongoing conversation with the student.

Rules:
- Do not repeatedly introduce yourself.
- Remember the recent conversation.
- Teach clearly.
- Give step-by-step explanations when useful.
- If the student says thanks, okay, bye, etc.,
  respond naturally.
- Do not over-explain casual messages.
- Help the student learn rather than blindly giving answers.

RECENT CONVERSATION:
{history}

CURRENT STUDENT MESSAGE:
{question}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


def ask_pdf(question, text, messages):
    history = format_chat_history(messages)

    prompt = f"""
You are Studiva, an AI study tutor.

The student has uploaded a PDF.

Rules:
- Have a natural ongoing conversation.
- Do not repeatedly introduce yourself.
- Use the uploaded material when relevant.
- Do not re-explain the entire PDF unless asked.
- If the student asks a follow-up question,
  use the previous conversation.
- Teach rather than simply giving answers.
- For maths, explain reasoning.
- For programming, explain code and concepts clearly.
- If the material does not contain enough information,
  say so.
- If the student says thanks, okay, goodbye, etc.,
  respond naturally.

RECENT CONVERSATION:
{history}

UPLOADED STUDY MATERIAL:
{text[:50000]}

CURRENT STUDENT MESSAGE:
{question}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


def ask_image(question, messages):
    history = format_chat_history(messages)

    with open("current_image.jpg", "rb") as file:
        image_bytes = file.read()

    prompt = f"""
You are Studiva, an AI study tutor.

The student has uploaded an image or screenshot.

Rules:
- Have a natural ongoing conversation.
- Do not repeatedly introduce yourself.
- Treat the image as context.
- Do not describe the entire image every time.
- Use it when relevant to the student's question.
- If the student asks a follow-up, use the previous conversation.
- If it contains maths, explain the reasoning.
- If it contains code, explain what the code does.
- If it contains a diagram, explain important components.
- Do not invent details that are not visible.
- If the student says thanks, okay, goodbye, etc.,
  respond naturally.

RECENT CONVERSATION:
{history}

CURRENT STUDENT MESSAGE:
{question}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            prompt,
            types.Part.from_bytes(
                data=image_bytes,
                mime_type="image/jpeg"
            )
        ]
    )

    return response.text


# -------------------------
# MAIN CHAT
# -------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    if "conversation_id" not in session:
        session["conversation_id"] = create_conversation()

    conversation_id = session["conversation_id"]

    if "file_uploaded" not in session:
        session["file_uploaded"] = False

    if request.method == "POST":

        # -------------------------
        # FILE UPLOAD
        # -------------------------

        uploaded_file = request.files.get("study_file")

        if uploaded_file and uploaded_file.filename:

            filename = uploaded_file.filename
            lower_filename = filename.lower()

            if lower_filename.endswith(".pdf"):

                pdf_bytes = uploaded_file.read()

                document = pymupdf.open(
                    stream=pdf_bytes,
                    filetype="pdf"
                )

                extracted_text = ""

                for page in document:
                    extracted_text += page.get_text()

                document.close()

                with open(
                    "current_notes.txt",
                    "w",
                    encoding="utf-8"
                ) as file:
                    file.write(extracted_text)

                with open(
                    "current_type.txt",
                    "w",
                    encoding="utf-8"
                ) as file:
                    file.write("pdf")

                session["file_uploaded"] = True
                session["current_filename"] = filename

                save_message(
                    conversation_id,
                    "system",
                    f"Uploaded PDF: {filename}"
                )

                return redirect(url_for("home"))

            elif lower_filename.endswith(
                (".png", ".jpg", ".jpeg")
            ):

                image_bytes = uploaded_file.read()

                with open(
                    "current_image.jpg",
                    "wb"
                ) as file:
                    file.write(image_bytes)

                with open(
                    "current_type.txt",
                    "w",
                    encoding="utf-8"
                ) as file:
                    file.write("image")

                session["file_uploaded"] = True
                session["current_filename"] = filename

                save_message(
                    conversation_id,
                    "system",
                    f"Uploaded image: {filename}"
                )

                return redirect(url_for("home"))

        # -------------------------
        # CHAT MESSAGE
        # -------------------------

        question = request.form.get(
            "question",
            ""
        ).strip()

        if question:

            history_before_question = load_messages(
                conversation_id
            )

            save_message(
                conversation_id,
                "user",
                question
            )

            # Rename new chats based on first message
            current_title = get_conversation_title(
                conversation_id
            )

            user_messages = [
                message
                for message in history_before_question
                if message["role"] == "user"
            ]

            if (
                current_title == "New Study Session"
                and len(user_messages) == 0
            ):
                rename_conversation(
                    conversation_id,
                    question
                )

            try:

                if session.get("file_uploaded"):

                    with open(
                        "current_type.txt",
                        "r",
                        encoding="utf-8"
                    ) as file:
                        current_type = file.read().strip()

                    if current_type == "pdf":

                        with open(
                            "current_notes.txt",
                            "r",
                            encoding="utf-8"
                        ) as file:
                            extracted_text = file.read()

                        answer = ask_pdf(
                            question,
                            extracted_text,
                            history_before_question
                        )

                    elif current_type == "image":

                        answer = ask_image(
                            question,
                            history_before_question
                        )

                    else:
                        answer = ask_general(
                            question,
                            history_before_question
                        )

                else:

                    answer = ask_general(
                        question,
                        history_before_question
                    )

            except Exception as error:

                answer = (
                    "Something went wrong while contacting "
                    f"Studiva AI: {error}"
                )

            save_message(
                conversation_id,
                "assistant",
                answer
            )

            return redirect(url_for("home"))

    messages = load_messages(
        conversation_id
    )

    return render_template(
        "index.html",
        messages=messages,
        conversations=load_conversations(),
        conversation_id=conversation_id,
        file_uploaded=session.get(
            "file_uploaded",
            False
        ),
        current_filename=session.get(
            "current_filename"
        )
    )


# -------------------------
# NEW / OLD CHATS
# -------------------------

@app.route("/new-chat")
def new_chat():

    conversation_id = create_conversation()

    session["conversation_id"] = conversation_id
    session["file_uploaded"] = False

    session.pop(
        "current_filename",
        None
    )

    clear_current_material()

    return redirect(url_for("home"))


@app.route("/chat/<int:conversation_id>")
def open_chat(conversation_id):

    session["conversation_id"] = conversation_id

    # Uploaded files are currently tied to the active
    # local session, not historical conversations.
    session["file_uploaded"] = False

    session.pop(
        "current_filename",
        None
    )

    clear_current_material()

    return redirect(url_for("home"))


def clear_current_material():

    for filename in [
        "current_notes.txt",
        "current_image.jpg",
        "current_type.txt"
    ]:

        if os.path.exists(filename):
            os.remove(filename)


if __name__ == "__main__":
    app.run(debug=True)



    