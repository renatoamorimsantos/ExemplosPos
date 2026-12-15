import tf, { input } from '@tensorflow/tfjs';


async function trainModel(inputXs, outputYs) {
        const model = tf.sequential()

        //primeira cadam da rede
        // entrada de 7 posicoes ( idade normalizada + 3 cores + 3 localizaoes) 
        // 80 neuironios  = aqui coloquei isso pq tem pouca base de treino
        // e consequentimente, amis processament ela vai usar 

        // a RelU age como um filtro:
        // e como se ela deixasse somente os dados interessantes seguirem viagem na rede 
        // se a informação chegou neste neuronio e positivo , passa para frente!
        // se for zero ou negativo pode jogar fora, nao vai servir para nada

        model.add(tf.layers.dense({ inputShape: [7], units: 80 , activation: 'relu'}))

        //saida : 3 neuronios
        // um para cada categoria 
        // activasion softmax noramliza a siada em probabilidades
        model.add(tf.layers.dense({units: 3,activation: 'softmax'}))

        // compilador moderno
        // optmizer adam (adaptive moment Estimation)
        // e um treinador pessial moderno para rede neurais:
        // ajusta os pesos de forma eficiente e inteligente 
        // aprender com historico de erros e acertos
        // model.compile({optimizer: 'adam'});
        // quanto maior a distante de previsoa de modelod  reposta correta 

        model.compile({ optimizer: 'adam', loss:'categoricalCrossentropy', metrics:['accuracy']});

        // treinamento do modelo 
        // verbose desabilita o log interno
        // epochs quantidade de vezes da lista
        // shuffle embaralha os dados para evitar vies 
        await model.fit(
            inputXs,
            outputYs,
            {
                verbose: 0,
                epochs: 100,
                shuffle: true,
                callbacks:{
                    onEpochEnd: (epoch, log) => console.log(
                        `Epoch: ${epoch}: loss = ${log.loss}`

                    )
                }
            }
        )
        return model
}

 const tensorPessoasNormalizada = [
 [0.33, 1, 0, 0, 1, 0, 0], //Erick
 [0, 0, 1, 0, 0, 1, 0], // Ana
 [1, 0, 0, 1, 0, 0, 1] // Carlos
 ]

 const labelsNomes = ["premium","medium","basic"];
 const tensorLabels = [
    [1, 0, 0], // primium - Erik
    [0, 1, 0], // medium - Ana
    [0, 0, 1] // basic - Carlos
 ]

 const inputXs = tf.tensor2d(tensorPessoasNormalizada);
 const outputYs = tf.tensor2d(tensorLabels);
 

 //inputXs.print();
 //outputYs.print();

 const model =  trainModel(inputXs, outputYs)
