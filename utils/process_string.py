# process_string.py
"""本文件用于处理字符串相关函数"""


def join_strings(strings):
    return ''.join(strings)


if __name__ == '__main__':
    strings = ['Méditerranée is a 1963 French experimental film directed by Jean-Daniel Pollet with assistance from '
               'Volker Schlöndorff.', 'It was written by Philippe Sollers and produced by Barbet Schroeder, '
                                      'with music by Antione Duhamel.', 'The 45 minute film is cited as one of '
                                                                        'Pollet\'s most influential films, '
                                                                        'which according to Jonathan Rosenbaum '
                                                                        'directly influenced Jean-Luc Goddard\'s '
                                                                        '"Contempt", released later the same year.',
               'Footage for the film was shot around the Mediterranean, including at a Greek temple, a Sicilian '
               'garden, the sea, and also features a fisherman, a bullfighter, and a girl on an operating table.']
    print(join_strings(strings))
