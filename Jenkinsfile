// Jenkins pipeline for the ferry AIS project.
// Every run: set up Python, run all unit tests, build the vessel exception
// report, and keep the test results and report with the build.
pipeline {
    agent any

    triggers {
        pollSCM('H/15 * * * *')   // check GitHub for new commits about every 15 minutes
        cron('H 6 * * *')         // and run once every morning regardless
    }

    environment {
        // Jenkins started by Homebrew does not see your shell PATH, so add it here.
        PATH = "/opt/homebrew/bin:/usr/local/bin:${env.PATH}"
    }

    options {
        timestamps()
        buildDiscarder(logRotator(numToKeepStr: '30'))
    }

    stages {
        stage('Set up Python') {
            steps {
                sh '''
                    python3 -m venv .ci-venv
                    . .ci-venv/bin/activate
                    pip install --quiet --upgrade pip
                    pip install --quiet pandas numpy pytest
                '''
            }
        }
        stage('Unit tests') {
            steps {
                sh '''
                    . .ci-venv/bin/activate
                    mkdir -p reports
                    pytest test_ais_validation.py test_fault_report.py -v --junitxml=reports/junit.xml
                '''
            }
        }
        stage('Vessel exception report') {
            steps {
                sh '''
                    . .ci-venv/bin/activate
                    python fault_report.py --input ferry_trips_final.csv --out reports
                '''
            }
        }
    }

    post {
        always {
            junit allowEmptyResults: true, testResults: 'reports/junit.xml'
            archiveArtifacts artifacts: 'reports/*', allowEmptyArchive: true
        }
    }
}
