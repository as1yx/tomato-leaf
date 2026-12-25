FILES = ['classifier.py', 'static_check.py']
"""One-time installer for an ATK board without a pre-existing boot.py."""

import os
import sys
import json


def exists(path):
    try:
        os.stat(path)
        return True
    except OSError:
        return False


def install():
    root = '/sdcard/tomato'
    if not exists(root):
        os.mkdir(root)
    # Disarm the installer before testing so an interrupted setup can be retried.
    used = root + '/install_used.py'
    if exists(used):
        os.remove(used)
    os.rename('/sdcard/boot.py', used)
    try:
        for name in FILES:
            destination = root + ('/main_ready.py' if name == 'main.py' else '/' + name)
            source = '/sdcard/tomato_stage_' + name
            if exists(source):
                if exists(destination):
                    os.remove(destination)
                os.rename(source, destination)
        if not exists(root + '/model.json') or not exists(root + '/tomato.kmodel'):
            raise ValueError('model bundle is incomplete')
        sys.path.insert(0, root)
        import gc
        import self_test
        self_test.run()
        gc.collect()
        import static_check
        comparisons = static_check.run()
        with open(root + '/board_parity.json', 'w') as stream:
            json.dump(comparisons, stream)
        if len(comparisons) < 4 or any(not row['labels_match'] or row['score_delta'] > 0.10 for row in comparisons):
            raise ValueError('KPU parity check failed')
        gc.collect()
        startup = '/sdcard/main.py'
        backup = root + '/factory_main.py.bak'
        previous = backup if not exists(backup) else root + '/previous_main.py'
        if exists(startup):
            if exists(previous):
                os.remove(previous)
            os.rename(startup, previous)
        try:
            os.rename(root + '/main_ready.py', startup)
        except OSError:
            if exists(previous) and not exists(startup):
                os.rename(previous, startup)
            raise
        with open(root + '/install_result.txt', 'w') as stream:
            stream.write('CanMV image self-test and KPU test passed. Startup installed.\n')
        print('TOMATO_INSTALL_OK')
    except Exception as error:
        with open(root + '/install_result.txt', 'w') as stream:
            sys.print_exception(error, stream)
        sys.print_exception(error)


install()
