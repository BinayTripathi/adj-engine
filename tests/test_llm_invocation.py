from adjugation_engine.pipeline import summarize_texts_with_llm


class FakeChatOllama1:
    # Not callable, but provides generate that returns OpenAI-like dict
    def generate(self, prompt):
        return {"choices": [{"text": "generated summary"}]}


class FakeChatOllama2:
    # Not callable, but provides generate that returns LangChain-like object
    class Gen:
        def __init__(self, text):
            self.text = text

    class Result:
        def __init__(self, text):
            self.generations = [[FakeChatOllama2.Gen(text)]]

    def generate(self, prompt):
        return FakeChatOllama2.Result("summary from generations")


def test_llm_generate_dict():
    llm = FakeChatOllama1()
    res = summarize_texts_with_llm(["some text"], llm=llm)
    assert "generated summary" in res


def test_llm_generate_generations():
    llm = FakeChatOllama2()
    res = summarize_texts_with_llm(["some text"], llm=llm)
    assert "summary from generations" in res
