from adjugation_engine.pipeline import summarize_texts_with_llm


class FakeChatRequiresMessages:
    def generate(self, messages):
        # expects a list of messages where the first has .content attribute
        if isinstance(messages, list) and hasattr(messages[0], "content"):
            return "ok: " + messages[0].content
        # simulate attribute error when a str is passed
        raise AttributeError("'str' object has no attribute 'content'")


def test_chat_message_wrapping():
    llm = FakeChatRequiresMessages()
    res = summarize_texts_with_llm(["hello world"], llm=llm)
    assert "ok: hello world" in res
