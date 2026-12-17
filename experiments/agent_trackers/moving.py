import sys;sys.path.insert(0,'../arena');import arena;S=arena.scenes
arena.scenes=lambda:(x for x in S() if x[0].split()[1]!='restarts')
arena.main(sys.argv[1])
