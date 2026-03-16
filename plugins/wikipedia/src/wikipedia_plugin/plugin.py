from wikipedia_plugin.wikipedia_search import wikipedia_search


def register(Context=None):
    return [wikipedia_search]
