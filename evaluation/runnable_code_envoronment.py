
def remove_words(list1, removewords):
    """Write a function to remove specific words from a given list."""
    def remove_word(word):
        if word in removewords:
            removewords.remove(word)
        else:
            removewords.append(word)
    remove_word(list1)
    for word in list1:
        remove_word(word)
assert remove_words(['red', 'green', 'blue', 'white', 'black', 'orange'],['white', 'orange'])==['red', 'green', 'blue', 'black']